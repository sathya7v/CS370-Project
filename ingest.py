"""ingest <pdf>: read one paper and add what it says to your lake.

The starter registers the PDF, reads the paper a few pages at a time with the extraction agent, and
checks the rows. write_rows (below) turns the extracted facts into rows of the VLA tables.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pdfplumber
import physical_ai_kdb
import yaml
from kdb_tools import guard
from kdb_tools.actions import Context
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects
from kdb_tools.agent import Chunk, Quote
from kdb_tools.annotate import highlight
from kdb_tools.locate import find_quote as locate_quote
from kdb_tools.media import sha256_of
from kdb_tools.tools import Checked, KdbTools
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator
from pydantic_ai import Agent, RunContext
from pydantic_ai.usage import UsageLimits

log = logging.getLogger(__name__)

STRICT_VALUES = True   # drop a result unless find_value puts its number inside the quote's box
MAX_ROWS = 1000        # query_objects refuses a larger limit

GENERIC_NAMES = {"ours", "our", "ourmodel", "ourmethod", "ourbestmodel", "ourapproach",
                 "ourpolicy", "thiswork", "proposed", "proposedmodel", "proposedmethod"}
GROUPS = ("task", "benchmark", "suite", "embodiment", "perturbation", "collection", "role")
FOLDER_GROUP = {"tasks": "task", "benchmarks": "benchmark", "embodiments": "embodiment",
                "perturbations": "perturbation", "collection": "collection", "roles": "role"}

# --- fixes for the gaps seen in the CoT-VLA run ---
# Collection methods for well-known datasets the extractor leaves blank. The label must match an ontology
# collection term (check ontology/.../collection/); change "Teleoperation" if yours is named differently.
KNOWN_COLLECTION = {"bridgedata": "Teleoperation", "berkeleyur5demonstrationdataset": "Teleoperation"}
# Alternate spellings, normalized: the key resolves to the value when looking up an existing entity.
NAME_ALIASES = {"bridgev2": "bridgedata", "bridgev1": "bridgedata", "bridgedatav2": "bridgedata"}
# A page with REF_LIMIT or more of these is a reference list: never extract facts from it.
REF_HITS = re.compile(r"arXiv|preprint|Proceedings|Conference on|pages\s*\d+", re.I)
REF_LIMIT = 10
# LIBERO is always the Franka Panda arm, so a missing or "Simulated" embodiment falls back to it.
LIBERO_EMBODIMENT = "Franka Emika Panda"
# Other names papers use for an ontology suite (normalized key -> ontology label).
SUITE_ALIASES = {"libero10": "LIBERO-Long", "liberolong10": "LIBERO-Long"}


# ---------------------------------------------------------------- names and ontology terms

def normalize(name: str) -> str:
    s = unicodedata.normalize("NFKC", name).lower().replace("π", "pi")
    s = re.sub(r"[\W_]+", "", s)
    return s.replace("pizero", "pi0")  # π0 == pi_0 == pi-zero


def read_terms(root: Path) -> list[dict]:
    """Every Term page under ontology/, read from its front matter."""
    ont = Path(root) / "ontology"
    out = []
    for p in sorted(ont.rglob("*.md")):
        try:
            text = p.read_text()
            if not text.startswith("---"):
                continue
            meta = yaml.safe_load(text.split("---", 2)[1]) or {}
        except Exception as e:
            log.warning("Cannot read %s: %s", p, e)
            continue
        if meta.get("type") != "Term" or not meta.get("iri"):
            continue  # skips ontology.md, index.md, Class and Property pages
        rel = p.relative_to(ont).parts
        kind = rel[1] if len(rel) > 2 else ""
        group = FOLDER_GROUP.get(kind)
        if group == "benchmark" and meta.get("broader"):
            group = "suite"                      # LIBERO-Long etc. are suites of LIBERO
        if p.stem == "perturbation":
            group = None                         # the generic parent term, never a real condition
        out.append({"group": group, "label": meta.get("pref_label") or meta.get("title"),
                    "alts": meta.get("alt_labels") or [], "iri": meta["iri"], "slug": p.stem,
                    "broader": meta.get("broader") or [], "path": "/ontology/" + "/".join(rel)})
    return out


def load_index(root: Path) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """({group: {normalized name: term IRI}}, {suite IRI: benchmark IRI})."""
    terms = read_terms(root)
    by_path = {t["path"]: t["iri"] for t in terms}
    idx: dict[str, dict[str, str]] = {g: {} for g in GROUPS}
    parent_of: dict[str, str] = {}
    for t in terms:
        if not t["group"]:
            continue
        for b in t["broader"]:
            if t["group"] == "suite" and b in by_path:
                parent_of[t["iri"]] = by_path[b]
        for name in [t["label"], t["slug"], *t["alts"]]:
            if isinstance(name, str):
                key = normalize(name)
                if idx[t["group"]].get(key, t["iri"]) != t["iri"]:
                    log.warning("Term name %r is ambiguous in %s; keeping the first", name, t["group"])
                    continue
                idx[t["group"]][key] = t["iri"]
    return idx, parent_of


def term_menu(root: Path) -> str:
    """The labels the agent may use, grouped, for every chunk's prompt."""
    groups: dict[str, set[str]] = {}
    for t in read_terms(root):
        if t["group"] and t["label"]:
            groups.setdefault(t["group"] + "s", set()).add(t["label"])
    return ("Ontology terms. Use these exact labels, never invent one. A LIBERO suite result uses benchmark "
            "'LIBERO' and the suite label as suite. SIMPLER and CALVIN have no suites: give the benchmark again as "
            "suite: " + " | ".join(f"{k}: " + "; ".join(sorted(v)) for k, v in groups.items()))


def as_list(value):
    """A list column as a Python list, whether the lake hands it back parsed or as JSON text."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    return list(value) if isinstance(value, (list, tuple)) else []


def known_names(ctx: Context, limit: int = 150) -> list[str]:
    tools = KdbTools(ctx.root, ctx=ctx)
    classes = {b["table"]: i for i, b in physical_ai_kdb.bindings().items()}
    names: set[str] = set()
    for table in ("models", "datasets"):
        for r in tools.query_objects(classes[table], limit=MAX_ROWS):
            names.update(n for n in [r.get("title"), *as_list(r.get("aliases"))] if isinstance(n, str))
    return sorted(names)[:limit]


# ---------------------------------------------------------------- what the agent returns

ALIASES = {"entity": ("name", "entity_name", "title"),
           "quote": ("source", "result_text", "text", "evidence", "passage", "excerpt"),
           "sentence": ("description", "summary"),
           "model": ("model_name",), "dataset": ("dataset_name",)}


def fix_keys(d):
    """Accept the field names small models actually use."""
    if not isinstance(d, dict):
        return d
    d = dict(d)
    for want, alts in ALIASES.items():
        if not d.get(want):
            for a in alts:
                if d.get(a):
                    d[want] = d[a]
                    break
    return d


def first_number(text):
    m = re.search(r"-?\d+(?:\.\d+)?", str(text))
    return m.group() if m else None


class LooseQuote(Quote):
    """A Quote whose quote and page may be missing: prune() recovers them from the page text."""

    quote: str = Field(default="", description="one sentence or table row copied word for word from the page")
    page: int = Field(default=0, description="the page number, counted from 1")

    @model_validator(mode="before")
    @classmethod
    def _fix_keys(cls, d):
        return fix_keys(d)

    @field_validator("page", mode="before")
    @classmethod
    def page_from_text(cls, v):
        if isinstance(v, str):
            m = re.search(r"\d+", v)
            return int(m.group()) if m else 0
        return v if v is not None else 0

    @field_validator("quote", mode="before")
    @classmethod
    def quote_text(cls, v):
        return "" if v is None else str(v)


class Fact(LooseQuote):
    entity: str = Field(description="the model or dataset the sentence is about, named as the paper names it")
    kind: Literal["model", "dataset", "benchmark"]
    sentence: str = Field(default="", description="one sentence in your own words that the quote supports")
    collection_method: str | None = Field(
        default=None, description="datasets only: how the data was collected, a collection label from the ontology list")

    @field_validator("kind", mode="before")
    @classmethod
    def clean_kind(cls, v):
        if isinstance(v, str):
            v = v.strip().lower()
            if v.endswith("s"):
                v = v[:-1]
        return v


class ResultFact(LooseQuote):
    model: str = Field(description="the model that got the number; never 'Ours', use the paper's real model name")
    task: str = Field(default="", description="task label from the ontology list")
    benchmark: str = Field(default="", description="benchmark label from the ontology list, e.g. 'LIBERO'")
    suite: str | None = None
    embodiment: str | None = None
    perturbation: str | None = None
    metric: str = Field(default="success rate")
    value: float
    value_text: str | None = Field(default=None, description="the number exactly as printed, e.g. '76.5'")

    @model_validator(mode="before")
    @classmethod
    def _value_from_printed(cls, d):
        d = fix_keys(d)
        if isinstance(d, dict):
            n = first_number(d["value_text"]) if d.get("value_text") is not None else None
            if n is not None:
                d["value"] = float(n)                    # the printed number, not a 0.539 fraction
                d["value_text"] = n
            elif "value" not in d and d.get("quote"):
                n = first_number(d["quote"])
                if n:
                    d["value"] = float(n)
        return d

    @field_validator("value", mode="before")
    @classmethod
    def number_from_text(cls, v):
        if isinstance(v, str):
            n = first_number(v)
            return float(n) if n else v
        return v

    @field_validator("value_text", mode="before")
    @classmethod
    def text_from_number(cls, v):
        return None if v is None else str(v)

    @field_validator("metric", mode="before")
    @classmethod
    def metric_default(cls, v):
        return str(v) if v else "success rate"


class TrainedOnFact(LooseQuote):
    model: str
    dataset: str
    role: str | None = Field(default=None, description="role label from the ontology list, e.g. 'Pretraining'")


class ChunkFacts(BaseModel):
    facts: list[Fact] = Field(default_factory=list)
    results: list[ResultFact] = Field(default_factory=list)
    trained_on: list[TrainedOnFact] = Field(default_factory=list)

    @field_validator("facts", "results", "trained_on", mode="before")
    @classmethod
    def skip_bad_items(cls, v, info):
        kind = {"facts": Fact, "results": ResultFact, "trained_on": TrainedOnFact}[info.field_name]
        if not isinstance(v, list):
            return []
        good = []
        for item in v:
            try:
                good.append(item if isinstance(item, kind) else kind.model_validate(item))
            except ValidationError as e:
                err = e.errors()[0]
                log.warning("Dropped %s item: field %s: %s | item=%s", info.field_name,
                            ".".join(str(x) for x in err["loc"]), err["msg"], str(item)[:250])
        return good


INSTRUCTIONS = (
    "You read pages of a research paper about vision-language-action robot models and return JSON with three "
    "lists. Use EXACTLY these field names. facts: {entity, kind ('model' or 'dataset'), sentence, quote, page, "
    "collection_method}. results: {model, task, benchmark, suite, embodiment, perturbation, metric, value, "
    "value_text, quote, page}. trained_on: {model, dataset, role, quote, page}. quote is one sentence or table row "
    "copied word for word from the page, and page is the page number. For results, value is the number exactly as "
    "printed (53.9, not 0.539) and the quote contains it. Every result needs a task, benchmark, suite and "
    "embodiment from the ontology list; SIMPLER and CALVIN have no suites, so repeat the benchmark as suite. Never "
    "write 'Ours' or 'This work': use the paper's real model name. Every model in a results table also needs a "
    "kind='model' fact, and every dataset a model is trained on needs a kind='dataset' fact with its "
    "collection_method. If you are unsure about an item, leave it out."
)


@dataclass
class Paper:
    """The paper being ingested, as the lake knows it."""

    pdf: Path
    sha256: str  # its key in kdb.media; every MediaRef that cites the paper names it

    @property
    def arxiv_id(self) -> str:
        return self.pdf.stem  # the library keeps each paper as papers/<arxiv-id>.pdf


@dataclass
class Ingested:
    paper: Paper
    facts: list[Fact]
    rows: list[str]  # what write_rows wrote, each as <table>/<iri>
    checked: Checked = field(default_factory=Checked)


def needle_sets(item) -> tuple[list[list[str]], bool]:
    """(word lists a recovered quote must contain, prefer the shortest match)."""
    if isinstance(item, ResultFact):
        n = first_number(item.value_text) if item.value_text else f"{item.value:g}"
        return [[item.model, n], [n]], True
    if isinstance(item, TrainedOnFact):
        return [[item.model, item.dataset], [item.dataset]], False
    return [[item.entity]], False


def find_sentence(texts: dict[int, str], order: list[int], sets: list[list[str]], short: bool):
    for needles in sets:
        for p in order:
            text = texts.get(p, "")
            lines = [c.strip() for c in text.split("\n")]
            sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
            cands = lines + sentences if short else sentences + lines
            hits = [c for c in cands if 12 <= len(c) <= 400 and all(n.lower() in c.lower() for n in needles if n)]
            if hits:
                return p, (min(hits, key=len) if short else hits[0])
    return None


def prune(chunk: Chunk, out: ChunkFacts) -> ChunkFacts:
    """Keep only items whose quote is on its page. A missing or wrong quote is replaced by a real line of the page
    that contains the entity or number; if none is found the item is dropped."""
    cache: dict[tuple, bool] = {}
    repaired = 0
    with pdfplumber.open(chunk.document) as doc:
        texts = {n: page_text(doc.pages[n - 1]) for n in chunk.pages}

        def ok(item) -> bool:
            key = (item.page, item.quote)
            if key not in cache:
                cache[key] = bool(item.quote) and item.page in chunk.pages and bool(
                    locate_quote(doc.pages[item.page - 1], item.quote))
            return cache[key]

        def keep(item) -> bool:
            nonlocal repaired
            if ok(item):
                return True
            order = ([item.page] if item.page in chunk.pages else []) + [n for n in chunk.pages if n != item.page]
            sets, short = needle_sets(item)
            found = find_sentence(texts, order, sets, short)
            if not found:
                return False
            item.page, item.quote = found
            if ok(item):
                repaired += 1
                return True
            return False

        before = len(out.facts) + len(out.results) + len(out.trained_on)
        out.facts = [f for f in out.facts if keep(f)]
        out.results = [r for r in out.results if keep(r)]
        out.trained_on = [t for t in out.trained_on if keep(t)]
    dropped = before - (len(out.facts) + len(out.results) + len(out.trained_on))
    log.info("Pages %s: kept %d items (%d recovered a quote from the page), dropped %d",
             chunk.pages, before - dropped, repaired, dropped)
    return out


def make_agent(model, root: Path | None = None, settings: dict | None = None) -> Agent[Chunk, ChunkFacts]:
    """One request per chunk: no tools (root is ignored), and bad quotes are repaired or dropped, not retried."""
    agent = Agent(model, deps_type=Chunk, output_type=ChunkFacts, instructions=INSTRUCTIONS,
                  retries=2, model_settings={"temperature": 0, **(settings or {})})

    @agent.output_validator
    def drop_bad_quotes(ctx: RunContext[Chunk], out: ChunkFacts) -> ChunkFacts:
        return prune(ctx.deps, out)

    return agent


# ---------------------------------------------------------------- reading the pages

def page_text(page) -> str:
    """The text of one PDF page. A two-column page is read as its left column, then its right column, so two
    tables printed side by side are never joined line by line."""
    words = page.extract_words()
    if not words:
        return ""
    mid = page.width / 2
    crossing = sum(1 for w in words if w["x0"] < mid - 2 and w["x1"] > mid + 2)
    left = sum(1 for w in words if w["x1"] <= mid + 2)
    right = sum(1 for w in words if w["x0"] >= mid - 2)
    if crossing <= 0.03 * len(words) and left > 30 and right > 30:
        a = page.crop((0, 0, mid, page.height)).extract_text() or ""
        b = page.crop((mid, 0, page.width, page.height)).extract_text() or ""
        return a + "\n--- right column ---\n" + b
    return page.extract_text() or ""


def page_texts(pdf: Path) -> list[str]:
    with pdfplumber.open(pdf) as doc:
        return [page_text(p) for p in doc.pages]


def estimate_tokens(text: str) -> int:
    return len(text) // 4 + len(INSTRUCTIONS) // 4


def extract_checked(agent: Agent[Chunk, ChunkFacts], pdf: Path, pages: list[int], prompt: str):
    """(output, cut): cut is True when the server reports far fewer prompt tokens than were sent."""
    result = agent.run_sync(prompt, deps=Chunk(pdf, pages), usage_limits=UsageLimits(request_limit=8))
    usage = result.usage
    if callable(usage):          # older pydantic-ai versions have usage() as a method
        usage = usage()
    log.info("Pages %s: %s requests, %s input tokens", pages,
             getattr(usage, "requests", "?"), getattr(usage, "input_tokens", "?"))
    used = getattr(usage, "input_tokens", None) or getattr(usage, "request_tokens", None)
    one_request = getattr(usage, "requests", 1) == 1
    cut = bool(used and one_request and used < 0.6 * estimate_tokens(prompt))
    if cut:
        log.warning("Pages %s: sent about %d tokens, server saw %d. The prompt was probably cut.",
                    pages, estimate_tokens(prompt), used)
    return result.output, cut


def extract(agent: Agent[Chunk, ChunkFacts], pdf: Path, pages: list[int], prompt: str) -> ChunkFacts:
    return extract_checked(agent, pdf, pages, prompt)[0]


def register(ctx: Context, pdf: Path, origin: str | None = None) -> Paper:
    """The PDF in kdb.media. Registering the same file again changes nothing."""
    pdf = Path(pdf).absolute()
    RegisterMedia().submit(ctx, {"path": str(pdf), "origin": origin or f"https://arxiv.org/abs/{pdf.stem}"})
    return Paper(pdf, sha256_of(pdf.read_bytes()))


def ingest(ctx: Context, pdf: Path, agent: Agent[Chunk, ChunkFacts], context: int, pages_per_chunk: int = 2,
           origin: str | None = None) -> Ingested:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO)
    paper = register(ctx, pdf, origin)
    menu = term_menu(ctx.root)
    known = "Known models and datasets: " + "; ".join(known_names(ctx))
    texts = page_texts(paper.pdf)
    facts, results, trained = [], [], []

    def run(pages: list[int]):
        skipped = {n: len(REF_HITS.findall(texts[n - 1])) for n in pages}
        skipped = {n: h for n, h in skipped.items() if h >= REF_LIMIT}
        if skipped:
            log.info("Skipping reference-list pages (page: hits) %s", skipped)
        pages = [n for n in pages if n not in skipped]
        if not pages:
            return []
        if all(len(texts[n - 1].strip()) < 200 for n in pages):
            return []                                   # blank or near-empty pages
        body = "\n".join(f"=== page {n} ===\n{texts[n - 1]}" for n in pages)
        prompt = f"{body}\n\n{menu}\n{known}"
        try:
            guard.check(prompt, context)
        except guard.PromptTooLong:
            if len(pages) > 1:
                log.warning("Pages %s are too long for the context; reading them one at a time", pages)
                return [o for n in pages for o in run([n])]
            log.warning("Page %s is too long for the context and is skipped", pages)
            return []
        try:
            out, cut = extract_checked(agent, paper.pdf, pages, prompt)
        except Exception as e:
            reason = repr(e.__cause__ or e)[:400]
            if len(pages) > 1:
                log.warning("Pages %s failed (%s); retrying one page at a time", pages, reason)
                return [o for n in pages for o in run([n])]
            log.warning("Page %s failed, skipped: %s", pages, reason)
            return []
        if cut and len(pages) > 1:
            return [o for n in pages for o in run([n])]
        return [out]

    saved_json = Path(ctx.root) / "extracted" / f"{paper.arxiv_id}.json"
    if os.environ.get("KDB_REPLAY") and saved_json.exists():
        # a teammate's extraction: no model calls, the same write_rows and checks run on this lake
        saved = ChunkFacts.model_validate_json(saved_json.read_text())
        facts, results, trained = saved.facts, saved.results, saved.trained_on
        log.info("Replaying %s from %s (no model calls)", paper.arxiv_id, saved_json)
    else:
        try:
            for start in range(0, len(texts), pages_per_chunk):
                pages = list(range(start + 1, min(start + pages_per_chunk, len(texts)) + 1))
                for out in run(pages):
                    facts += out.facts
                    results += out.results
                    trained += out.trained_on
        except KeyboardInterrupt:
                log.warning("Interrupted: writing what was extracted so far (%d facts, %d results, %d trained_on)",
                len(facts), len(results), len(trained))
        if facts or results or trained:
            saved_json.parent.mkdir(parents=True, exist_ok=True)
            saved_json.write_text(
            ChunkFacts(facts=facts, results=results, trained_on=trained)
                        .model_dump_json(indent=1),
                        encoding="utf-8"
)

    log.info("Extracted %d facts, %d results, %d trained_on", len(facts), len(results), len(trained))
    rows = write_rows(ctx, paper, facts, results, trained)
    return Ingested(paper, facts, rows, check(ctx, rows))


def check(ctx: Context, rows: list[str]) -> Checked:
    """okf-validate and okf-ground on these rows only, so an error an earlier ingest left does not fail this one.

    Name each row <table>/<iri>: that is the path of every finding on it."""
    return KdbTools(ctx.root, ctx=ctx).check_pages(rows) if rows else Checked()


# ---------------------------------------------------------------- turning facts into rows

def write_rows(ctx: Context, paper: Paper, facts: list[Fact], results=(), trained=()) -> list[str]:
    tools = KdbTools(ctx.root, ctx=ctx)
    action = UpsertObjects()
    bindings = physical_ai_kdb.bindings()
    classes = {b["table"]: iri for iri, b in bindings.items()}
    by_table = {b["table"]: b for b in bindings.values()}
    idx, parent_of = load_index(ctx.root)
    has_suites = set(parent_of.values())
    log.info("Loaded ontology terms: %s", {g: len(v) for g, v in idx.items()})
    rows_written: list[str] = []

    # ---------------- helpers ----------------

    def make_iri(table, name):
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower().replace("π", "pi")).strip("-")[:60] or "entity"
        return ctx.iri_base + table + "/" + slug + "-" + hashlib.sha1(normalize(name).encode()).hexdigest()[:8]

    def union(boxes):
        return [min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes)]

    def inside(inner, outer, tol=2.0):
        return (inner[0] >= outer[0] - tol and inner[1] >= outer[1] - tol
                and inner[2] <= outer[2] + tol and inner[3] <= outer[3] + tol)

    def col(table, *names, hint=None, required=True):
        cols = list(by_table[table]["columns"])
        for n in names:
            if n in cols:
                return n
        if hint:
            for c in cols:
                if hint in c.lower():
                    return c
        if required:
            raise RuntimeError(f"{table}: no column among {names} (hint {hint!r}); its columns are {cols}")
        return None

    def term(label, group):
        return idx[group].get(normalize(label)) if label else None

    def value_ok(r, ev):
        """The number is printed in the quote, equals value, and find_value puts it inside the quote's box."""
        printed = re.findall(r"\d+(?:\.\d+)?", r.quote)
        text = (r.value_text or "").strip().rstrip("%")
        if not text:                                    # the model left it out: find the printed number ourselves
            text = next((t for t in printed if abs(float(t) - r.value) < 1e-9), "")
        try:
            if abs(float(text) - r.value) > 1e-9:
                return False
        except ValueError:
            return False
        if text not in printed:
            return False
        if not STRICT_VALUES:
            return True
        try:
            m = tools.find_value(paper.arxiv_id, r.page, text)
        except Exception as e:
            log.warning("find_value failed for %s on p.%s: %s", text, r.page, e)
            return False
        return bool(getattr(m, "found", False) and any(inside(b, ev["bbox"]) for b in (m.boxes or [])))

    def clean(table, row):
        """Only the table's own columns (plus iri): rows read back from the lake carry extra keys."""
        allowed = set(by_table[table]["columns"]) | {"iri"}
        return {k: v for k, v in row.items() if k in allowed and v is not None}

    # ---------------- in-memory state ----------------

    candidates = {t: list(tools.query_objects(classes[t], limit=MAX_ROWS)) for t in ("models", "datasets")}
    old_results = list(tools.query_objects(classes["results"], limit=MAX_ROWS))   # before this paper's rows
    state = {"models": {}, "datasets": {}}
    is_new = {"models": set(), "datasets": set()}
    changed = {"models": set(), "datasets": set()}
    marks, located = [], {}
    coll_col = col("datasets", "collection", hint="collect", required=False)
    other = {"models": "datasets", "datasets": "models"}

    def names_of(row):
        return [normalize(n) for n in [row.get("title"), *as_list(row.get("aliases"))] if isinstance(n, str)]

    def find_entity(table, name):
        wanted = normalize(name)
        wanted = NAME_ALIASES.get(wanted, wanted)       # Bridge-V2 -> Bridge Data
        matches = [r for r in candidates[table] if wanted in names_of(r)]
        if len(matches) > 1:
            log.warning("Ambiguous match for %r; skipping", name)
            return "ambiguous"
        return matches[0] if matches else None

    def clashes(table, name):
        """True if the other table already uses this name: one name is one entity."""
        wanted = normalize(name)
        return any(wanted in names_of(r) for r in candidates[other[table]])

    def get_row(table, name, create, extra=None):
        existing = find_entity(table, name)
        if existing == "ambiguous" or (existing is None and not create):
            return None
        if existing is None and clashes(table, name):
            log.warning("Skipping %r: the %s table already has an entity with that name", name, other[table])
            return None
        iri = existing["iri"] if existing else make_iri(table, name)
        row = state[table].get(iri)
        if row is None:
            base = dict(existing or {})
            base.update(iri=iri, title=base.get("title") or name,
                        aliases=as_list(base.get("aliases")),
                        description=base.get("description") or "",
                        evidence=[e for e in as_list(base.get("evidence")) if isinstance(e, dict)])
            if existing is None:
                if extra:
                    base.update(extra)          # only new rows get their collection method
                is_new[table].add(iri)
                candidates[table].append(base)
            row = state[table][iri] = base
        return row

    def locate(page, quote):
        key = (page, quote)
        if key not in located:
            m = tools.find_quote(paper.arxiv_id, page, quote)
            if not m.found or not m.boxes:
                log.warning("Dropping, quote not found on p.%s: %s", page, quote)
                located[key] = None
            else:
                bbox = union(m.boxes)
                located[key] = {"sha256": paper.sha256, "page": page, "bbox": bbox, "quote": quote}
                marks.append((page, quote, "ev-" + hashlib.sha1(f"{page}|{quote}".encode()).hexdigest()[:10], bbox))
        return located[key]

    def taken(table, name, iri):
        """True if another row of this table already has the name: one name is one entity."""
        wanted = normalize(name)
        return any(r["iri"] != iri and wanted in names_of(r) for r in candidates[table])

    def attach(table, row, table_name, ev, sentence):
        if any(e.get("sha256") == ev["sha256"] and e.get("page") == ev["page"] and e.get("quote") == ev["quote"]
               for e in row["evidence"]):
            return
        if (normalize(table_name) != normalize(row["title"]) and table_name not in row["aliases"]
                and not clashes(table, table_name) and not taken(table, table_name, row["iri"])):
            row["aliases"].append(table_name)
        if sentence and sentence not in row["description"]:
            row["description"] = (row["description"] + " " + sentence).strip()
        row["evidence"].append(ev)
        changed[table].add(row["iri"])

    # ---------------- one name, one entity: drop an alias that another row of the same table owns ----------------

    cleaned: set[str] = set()
    fixed = []
    for table in ("models", "datasets"):
        owner: dict[str, str] = {}
        for r in candidates[table]:                         # a title always keeps its name
            if isinstance(r.get("title"), str):
                owner.setdefault(normalize(r["title"]), r["iri"])
        for r in candidates[table]:
            before = [a for a in as_list(r.get("aliases")) if isinstance(a, str)]
            kept = [a for a in before if owner.setdefault(normalize(a), r["iri"]) == r["iri"]]
            if len(kept) != len(before):
                log.info("Removing aliases %s from %s: another row already has that name",
                         [a for a in before if a not in kept], r["iri"])
                r["aliases"] = kept
                fixed.append((table, r["title"]))
    for table, title in fixed:
        row = get_row(table, title, create=False)
        if row:
            changed[table].add(row["iri"])
            cleaned.add(row["iri"])

    # ---------------- "Ours" resolves to the paper's own model ----------------

    counts: dict[str, int] = {}
    for f in facts:
        if f.kind == "model" and normalize(f.entity) not in GENERIC_NAMES:
            counts[f.entity] = counts.get(f.entity, 0) + 1
    paper_model = max(counts, key=counts.get) if counts else None

    def resolve(name):
        if normalize(name) in GENERIC_NAMES:
            if paper_model:
                log.warning("Resolving %r to %r", name, paper_model)
            return paper_model
        return name

    wanted = {normalize(resolve(r.model) or "") for r in results} | \
             {normalize(resolve(t.model) or "") for t in trained}
    if paper_model:
        wanted.add(normalize(paper_model))

    # ---------------- 1. model and dataset facts ----------------

    for f in facts:
        if f.kind not in ("model", "dataset"):
            continue
        table = "models" if f.kind == "model" else "datasets"
        name = resolve(f.entity)
        if not name:
            continue
        extra, create = None, True
        if table == "datasets":
            method = (term(f.collection_method, "collection")
                      or term(KNOWN_COLLECTION.get(normalize(name)), "collection"))
            if coll_col and method:
                extra = {coll_col: [method]}
            elif coll_col and find_entity("datasets", name) is None:
                create = False  # a new dataset needs a collection-method term
                log.warning("Skipping new dataset %r: unresolved collection method %r", name, f.collection_method)
        if table == "models" and normalize(name) not in wanted:
            create = False          # cited baselines and components don't get a row of their own
        row = get_row(table, name, create=create, extra=extra)
        ev = locate(f.page, f.quote) if row else None
        if row and ev:
            attach(table, row, name, ev, f.sentence or f.quote)

    # ---------------- 2. results ----------------

    res_rows: dict[str, dict] = {}
    m_col = col("results", "model", hint="model")
    libero = term("LIBERO", "benchmark")
    libero_emb = term(LIBERO_EMBODIMENT, "embodiment")
    for r in results:
        name = resolve(r.model)
        task = term(r.task, "task") or term("Robot manipulation", "task")
        bench = term(r.benchmark, "benchmark")
        suite = term(r.suite, "suite") or term(SUITE_ALIASES.get(normalize(r.suite or "")), "suite")
        if bench is None:                                   # the agent put a suite in the benchmark field
            as_suite = term(r.benchmark, "suite")
            if as_suite:
                suite, bench = suite or as_suite, parent_of.get(as_suite)
        if bench is None and suite:
            bench = parent_of.get(suite)
        if suite is None and bench is not None and bench not in has_suites:
            suite = bench                                   # SIMPLER, CALVIN: no suites, the benchmark is the suite
        emb = term(r.embodiment, "embodiment")
        if bench is not None and bench == libero:
            emb = emb or libero_emb                         # "Simulated" or missing: LIBERO is the Franka Panda
            # The model often puts one suite on every column of a LIBERO table row.
            # The column name (Spatial, Object, Goal, Long) is the real suite.
            col_name = re.sub(r"[^A-Za-z]", "", r.metric).lower()
            if col_name == "average":
                log.info("Skipping LIBERO average column (no suite): %s", r.quote[:60])
                continue
            by_column = term(f"LIBERO-{col_name}", "suite")
            if by_column:
                suite = by_column
                r.metric = "success rate"
        missing = [n for n, v in (("task", task), ("benchmark", bench), ("suite", suite), ("embodiment", emb)) if not v]
        if not name or missing:
            log.warning("Dropping result (%s missing or unresolved): %s", ", ".join(missing) or "model", r)
            continue
        ev = locate(r.page, r.quote)
        if not ev:
            continue
        if not value_ok(r, ev):
            log.warning("Dropping result: value %r is not verified inside its quote %r", r.value, r.quote)
            continue
        model = get_row("models", name, create=True)
        if not model:
            continue
        attach("models", model, name, ev, f"{name} is evaluated on {r.suite or r.benchmark} in this paper.")
        row = {
            "iri": make_iri("results", f"{name}|{task}|{bench}|{suite}|{emb}|{r.perturbation}|"
                                       f"{r.metric}|{r.value}|{paper.arxiv_id}"),
            "title": f"{name} on {r.suite or r.benchmark}",
            m_col: model["iri"], "task": task, "benchmark": bench, "suite": suite, "embodiment": emb,
            "trials_reported": False, "value": r.value, "metric": r.metric, "evidence": [ev],
        }
        pert = term(r.perturbation, "perturbation")
        if pert:
            row["perturbation"] = pert
        res_rows[row["iri"]] = row
    res_list = list(res_rows.values())

    # ---------------- 3. trained_on ----------------

    tr_rows: dict[str, dict] = {}
    tm_col = col("trained_on", "model", hint="model")
    td_col = col("trained_on", "dataset", hint="dataset")
    for t in trained:
        name = resolve(t.model)
        role = term(t.role, "role")
        data = get_row("datasets", t.dataset, create=False) if (name and role) else None
        ev = locate(t.page, t.quote) if data else None
        model = get_row("models", name, create=True) if ev else None
        if not (ev and model):
            log.warning("Dropping trained_on %s -> %s (model, dataset, role %r or quote unresolved)",
                        t.model, t.dataset, t.role)
            continue
        attach("models", model, name, ev, f"{name} is trained on {t.dataset}.")
        attach("datasets", data, t.dataset, ev, "")
        iri = make_iri("trained_on", f"{name}|{t.dataset}|{paper.arxiv_id}")
        tr_rows[iri] = {"iri": iri, tm_col: model["iri"], td_col: data["iri"], "role": role, "evidence": [ev]}

    # ---------------- 4. the paper row ----------------

    paper_iri = ctx.iri_base + "papers/" + paper.arxiv_id
    try:
        from pypdf import PdfReader
        md = PdfReader(str(paper.pdf)).metadata
        title = md.title if md and md.title else paper.arxiv_id
    except Exception:
        title = paper.arxiv_id
    old_paper = tools.get_object(paper_iri)
    if old_paper and old_paper.get("title"):
        title = old_paper["title"]
    paper_row = {"iri": paper_iri, "title": title, "arxiv_id": paper.arxiv_id, "media": paper.sha256}

    # ---------------- 5. contested: same conditions, another paper, a different number ----------------

    def condition_key(row):
        return tuple(str(row.get(c)) for c in (m_col, "task", "benchmark", "suite", "embodiment", "perturbation", "metric"))

    earlier: dict[tuple, list[dict]] = {}
    for old in old_results:
        evs = [e for e in as_list(old.get("evidence")) if isinstance(e, dict)]
        if evs and evs[0].get("sha256") != paper.sha256:
            earlier.setdefault(condition_key(old), []).append(old)

    contested_rows: dict[str, dict] = {}
    for new in res_list:
        for old in earlier.get(condition_key(new), []):
            if old.get("value") is None or abs(float(old["value"]) - new["value"]) < 1e-9:
                continue
            old_ev = [e for e in as_list(old.get("evidence")) if isinstance(e, dict)][0]
            iri = make_iri("contested", old["iri"] + "|" + new["iri"])
            contested_rows[iri] = {
                "iri": iri,
                "claim": f"{old['iri']}#evidence/0",
                "disputed_by": [f"{new['iri']}#evidence/0"],
                "evidence": [old_ev, new["evidence"][0]],
            }
            log.warning("Contested: %s reports %s, this paper reports %s", old["iri"], old["value"], new["value"])

    # ---------------- 6. highlight once, register the copy ----------------

    if marks:
        marked = ctx.root / "annotated" / paper.pdf.name
        marked.parent.mkdir(parents=True, exist_ok=True)
        source = marked if marked.exists() else paper.pdf       # keep the seed's highlights
        tmp = marked.with_suffix(".tmp.pdf")
        ok = highlight(source, tmp, marks)
        if not all(ok):
            tmp.unlink(missing_ok=True)
            raise ValueError("One or more PDF quotes could not be highlighted.")
        tmp.replace(marked)
        RegisterMedia().submit(ctx, {"path": f"annotated/{paper.pdf.name}",
                                     "origin": "Highlights created by kdb ingest",
                                     "annotates": paper.sha256})

    # ---------------- 7. save, in dependency order ----------------

    def output_rows(table):
        out = []
        for iri in changed[table]:
            r = dict(state[table][iri])
            if not r.get("aliases") and r["iri"] not in cleaned:
                r.pop("aliases", None)
            out.append(r)
        return out

    def save_rows(table, rows):
        rows = [clean(table, r) for r in rows]
        if not rows:
            return
        params = {"class_iri": classes[table], "rows": rows}
        plan = action.dry_run(ctx, params)
        if len(plan.row_edits) < len(rows):
            log.warning("%s: %d rows submitted, %d edits planned. Plan: %s", table, len(rows), len(plan.row_edits), plan)
        if plan.row_edits:
            action.submit(ctx, params, plan)
            rows_written.extend(f"{table}/{r['iri']}" for r in rows)

    save_rows("papers", [paper_row])
    save_rows("models", output_rows("models"))
    save_rows("datasets", output_rows("datasets"))
    save_rows("results", res_list)
    save_rows("trained_on", list(tr_rows.values()))
    save_rows("contested", list(contested_rows.values()))
    return rows_written
