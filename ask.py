"""ask "<question>": answer from your lake alone, citing evidence for every sentence.



An agent that reads the rows of the VLA tables with search tools, and an answer whose every claim names a

row and the entries of that row's evidence that support it. The validator repairs a claim whose row or

evidence index is slightly off and drops one it cannot repair; only when nothing usable is left does it

send the model back for another try. The agent cannot write: it has no action tools.



Yours here: the instructions, the search tools (find_results, find_trained_on, search_entities, list_papers)

and render(), which prints each claim with its paper, page and quote.

"""



from __future__ import annotations



import functools

import hashlib

import json

import logging

import re

import sqlite3

import subprocess

import sys

from datetime import datetime

from pathlib import Path



import pdfplumber

import physical_ai_kdb

from kdb_tools.actions import Context

from kdb_tools.actions.objects import UpsertObjects

from kdb_tools.tools import KdbTools, ToolInputError

from pydantic import BaseModel, Field, field_validator, model_validator

from pydantic_ai import Agent, ModelRetry, RunContext

from pydantic_ai.usage import UsageLimits



log = logging.getLogger(__name__)



MAX_ROWS = 1000  # query_objects refuses a larger limit



INSTRUCTIONS = (

    "You answer questions using only a lake of rows about vision-language-action robot models: papers, models, "

    "datasets, trained_on links and results. Never use outside knowledge, and never write a number, name or "

    "claim that is not in a row you retrieved.\n"

    "How to work:\n"

    "- For a number or a comparison, call find_results (filter by model, by benchmark or suite such as 'libero' "

    "or 'libero-long', by embodiment). Result values are percentages as printed in the paper.\n"

    "- For what a model was trained on, or which models used a dataset, call find_trained_on.\n"

    "- For what a model or dataset is, call search_entities, then get_object to read its evidence.\n"

    "- Call list_papers to see which papers are in the lake.\n"

    "How to answer:\n"

    "- Write each sentence of the answer as one claim. A claim names ONE row by its iri, copied exactly as a "

    "tool returned it, and the indexes of the entries of that row's evidence that support it. A results or "

    "trained_on row normally has a single evidence entry, index 0. A models or datasets row has several: call "

    "get_object and use the index shown next to the quote you rely on.\n"

    "- Name the model, benchmark or suite, and the paper in the claim text. If the same model has different "

    "values in different papers, report both and say they differ.\n"

    "- Keep the answer short: a few claims.\n"

    "- Return JSON with exactly these fields: answerable (true or false), claims (a list of {text, object, "

    "evidence}), note.\n"

    "- If the rows do not contain the answer, set answerable to false, leave claims empty, and say in note what "

    "is missing. The lake holds only the papers that were ingested, so an absent paper is a normal reason."

)





# ---------------------------------------------------------------- what the agent returns



CLAIM_ALIASES = {

    "text": ("claim", "sentence", "statement", "content"),

    "object": ("iri", "row", "row_iri", "object_iri", "source", "object_id"),

    "evidence": ("evidence_indexes", "evidence_indices", "evidence_index", "indexes", "indices"),

}





class Claim(BaseModel):

    text: str = Field(default="", description="one sentence of the answer, in your own words")

    object: str = Field(default="", description="the iri of the row the evidence is on")

    evidence: list[int] = Field(

        default_factory=list, description="indexes into that row's evidence list, counted from 0"

    )



    @model_validator(mode="before")

    @classmethod

    def _fix_keys(cls, d):

        """Accept the field names small models actually use."""

        if not isinstance(d, dict):

            return d

        d = dict(d)

        for want, alts in CLAIM_ALIASES.items():

            if d.get(want) in (None, "", []):

                for a in alts:

                    if d.get(a) not in (None, "", []):

                        d[want] = d[a]

                        break

        return d



    @field_validator("text", "object", mode="before")

    @classmethod

    def _to_text(cls, v):

        return "" if v is None else str(v).strip()



    @field_validator("evidence", mode="before")

    @classmethod

    def _to_indexes(cls, v):

        """[0], 0, "0", "0, 1" and ["0"] all become a list of ints."""

        if v is None:

            return []

        if isinstance(v, (int, float)):

            return [int(v)]

        if isinstance(v, str):

            return [int(x) for x in re.findall(r"\d+", v)]

        if isinstance(v, (list, tuple)):

            out = []

            for x in v:

                if isinstance(x, (int, float)):

                    out.append(int(x))

                elif isinstance(x, str):

                    out += [int(n) for n in re.findall(r"\d+", x)]

            return out

        return []





class Answer(BaseModel):

    answerable: bool = Field(default=True, description="false when the rows do not contain the answer")

    claims: list[Claim] = Field(default_factory=list)

    note: str = Field(default="", description="when not answerable, what is missing")



    @field_validator("claims", mode="before")

    @classmethod

    def _skip_bad_claims(cls, v):

        """A claim that cannot be read is dropped instead of failing the whole answer."""

        if not isinstance(v, list):

            return []

        good = []

        for item in v:

            try:

                good.append(item if isinstance(item, Claim) else Claim.model_validate(item))

            except Exception as e:  # noqa: BLE001 - any malformed item is skipped

                log.warning("Dropped an unreadable claim: %s | item=%s", e, str(item)[:200])

        return good



    @field_validator("note", mode="before")

    @classmethod

    def _note_text(cls, v):

        return "" if v is None else str(v)





# ---------------------------------------------------------------- helpers over the lake





def _retry(fn):

    @functools.wraps(fn)

    def wrapped(*args, **kwargs):

        try:

            return fn(*args, **kwargs)

        except ToolInputError as e:  # a call the model should correct: it gets the message

            raise ModelRetry(str(e)) from e



    return wrapped





@functools.lru_cache(maxsize=1)

def _bindings():

    b = physical_ai_kdb.bindings()

    return {x["table"]: iri for iri, x in b.items()}, {x["table"]: x for x in b.values()}





def _col(table, *names, hint):

    cols = list(_bindings()[1][table]["columns"])

    for n in names:

        if n in cols:

            return n

    for c in cols:

        if hint in c.lower():

            return c

    raise RuntimeError(f"{table}: no column among {names} (hint {hint!r}); its columns are {cols}")





def _rows(tools: KdbTools, table: str) -> list[dict]:

    return list(tools.query_objects(_bindings()[0][table], limit=MAX_ROWS))





def _as_list(value):

    if isinstance(value, str):

        try:

            value = json.loads(value)

        except ValueError:

            return []

    return list(value) if isinstance(value, (list, tuple)) else []





def _norm(s) -> str:

    return re.sub(r"[\W_]+", "", str(s).lower().replace("π", "pi"))





def _slug(iri):

    return str(iri).rstrip("/").rsplit("/", 1)[-1] if iri else None





def _names(row) -> list[str]:

    return [n for n in [row.get("title"), *_as_list(row.get("aliases"))] if isinstance(n, str)]





def _evidence(row) -> list[dict]:

    return [e for e in _as_list((row or {}).get("evidence")) if isinstance(e, dict)]





def _cut(text, n=250):

    text = " ".join(str(text or "").split())

    return text if len(text) <= n else text[:n] + "..."





def _brief(e: dict, i: int) -> dict:

    return {"index": i, "page": e.get("page"), "quote": _cut(e.get("quote"))}





def _papers_by_sha(tools: KdbTools) -> dict[str, str]:

    media, arxiv = _col("papers", "media", hint="media"), _col("papers", "arxiv_id", hint="arxiv")

    return {r.get(media): r.get(arxiv) for r in _rows(tools, "papers") if r.get(media)}





def _paper_of(row, papers) -> str | None:

    ev = _evidence(row)

    return papers.get(ev[0].get("sha256")) if ev else None





def _resolve_row(tools: KdbTools, ref: str) -> dict | None:

    """The row a claim points at. Exact iri first; then an iri the model shortened or mistyped, matched by its

    last path segment against the rows of every table."""

    ref = (ref or "").strip().strip("<>\"'")

    if not ref:

        return None

    try:

        row = tools.get_object(ref)

    except Exception:  # noqa: BLE001 - a malformed iri is not an error here, just no match

        row = None

    if row:

        return row

    wanted = _slug(ref)

    for table in ("results", "trained_on", "models", "datasets", "papers"):

        for r in _rows(tools, table):

            if r["iri"] == ref or _slug(r["iri"]) == wanted:

                return tools.get_object(r["iri"]) or r

    return None





def _fix_indexes(indexes: list[int], n: int) -> list[int]:

    """Indexes that exist. A 1-based index is shifted down; a row with one entry is cited by its only entry.

    A row with several entries and no valid index gives [], so the claim is dropped rather than mis-cited."""

    out: list[int] = []

    for i in indexes:

        if 0 <= i < n:

            out.append(i)

        elif 0 <= i - 1 < n:

            out.append(i - 1)

    out = sorted(set(out))

    if not out and n == 1:

        out = [0]

    return out





# ---------------------------------------------------------------- the agent





def make_agent(model, settings: dict | None = None, retries: int = 4) -> Agent[KdbTools, Answer]:

    agent = Agent(

        model,

        deps_type=KdbTools,

        output_type=Answer,

        instructions=INSTRUCTIONS,

        retries=retries,

        model_settings={"temperature": 0, **(settings or {})},

    )



    @agent.tool

    @_retry

    def list_classes(ctx: RunContext[KdbTools]) -> list[dict]:

        """Every class with its status and the table that holds its rows."""

        return ctx.deps.list_classes()



    @agent.tool

    @_retry

    def list_papers(ctx: RunContext[KdbTools]) -> list[dict]:

        """The papers in the lake, by arXiv id."""

        arxiv = _col("papers", "arxiv_id", hint="arxiv")

        return [{"arxiv_id": r.get(arxiv), "iri": r["iri"]} for r in _rows(ctx.deps, "papers")]



    @agent.tool

    @_retry

    def search_entities(ctx: RunContext[KdbTools], text: str, kind: str | None = None) -> list[dict]:

        """Find models and datasets whose name, alias or description contains text. kind is 'model', 'dataset' or

        empty for both. Returns iri, kind, title, aliases and how many evidence entries the row has."""

        wanted, out = _norm(text), []

        for table, k in (("models", "model"), ("datasets", "dataset")):

            if kind and not k.startswith(kind.lower().rstrip("s")):

                continue

            for r in _rows(ctx.deps, table):

                hay = [_norm(n) for n in _names(r)] + [_norm(r.get("description") or "")]

                if wanted and any(wanted in h for h in hay):

                    out.append(

                        {

                            "iri": r["iri"],

                            "kind": k,

                            "title": r.get("title"),

                            "aliases": _as_list(r.get("aliases")),

                            "evidence_entries": len(_evidence(r)),

                        }

                    )

        return out[:25]



    @agent.tool

    @_retry

    def find_results(

        ctx: RunContext[KdbTools],

        model: str | None = None,

        benchmark: str | None = None,

        embodiment: str | None = None,

        perturbation: str | None = None,

        limit: int = 40,

    ) -> list[dict]:

        """Benchmark results. Every filter is optional and matches part of a name: model 'openvla', benchmark or

        suite 'libero' or 'libero-long' or 'calvin', embodiment 'franka', perturbation 'language'. Each row has

        the model, benchmark, suite, embodiment, perturbation, metric, value, the paper and its iri."""

        tools = ctx.deps

        m_col = _col("results", "model", hint="model")

        models = {r["iri"]: r for r in _rows(tools, "models")}

        papers = _papers_by_sha(tools)

        out = []

        for r in _rows(tools, "results"):

            mrow = models.get(r.get(m_col), {})

            if model and not any(_norm(model) in _norm(n) for n in _names(mrow)):

                continue

            if (

                benchmark

                and _norm(benchmark) not in _norm(_slug(r.get("benchmark")) or "")

                and _norm(benchmark) not in _norm(_slug(r.get("suite")) or "")

            ):

                continue

            if embodiment and _norm(embodiment) not in _norm(_slug(r.get("embodiment")) or ""):

                continue

            if perturbation and _norm(perturbation) not in _norm(_slug(r.get("perturbation")) or ""):

                continue

            out.append(

                {

                    "iri": r["iri"],

                    "model": mrow.get("title"),

                    "benchmark": _slug(r.get("benchmark")),

                    "suite": _slug(r.get("suite")),

                    "embodiment": _slug(r.get("embodiment")),

                    "perturbation": _slug(r.get("perturbation")),

                    "metric": r.get("metric"),

                    "value": r.get("value"),

                    "paper": _paper_of(r, papers),

                    "evidence_entries": len(_evidence(r)),

                }

            )

        out.sort(key=lambda x: (str(x["model"]), str(x["suite"]), str(x["paper"])))

        return out[: max(1, min(limit, 60))]



    @agent.tool

    @_retry

    def find_trained_on(

        ctx: RunContext[KdbTools], model: str | None = None, dataset: str | None = None

    ) -> list[dict]:

        """Which model was trained on which dataset, with its role (pretraining, fine-tuning, ...). Filter by part

        of a model name and/or a dataset name; both optional."""

        tools = ctx.deps

        tm, td = _col("trained_on", "model", hint="model"), _col("trained_on", "dataset", hint="dataset")

        models = {r["iri"]: r for r in _rows(tools, "models")}

        datasets = {r["iri"]: r for r in _rows(tools, "datasets")}

        papers = _papers_by_sha(tools)

        out = []

        for r in _rows(tools, "trained_on"):

            m, d = models.get(r.get(tm), {}), datasets.get(r.get(td), {})

            if model and not any(_norm(model) in _norm(n) for n in _names(m)):

                continue

            if dataset and not any(_norm(dataset) in _norm(n) for n in _names(d)):

                continue

            out.append(

                {

                    "iri": r["iri"],

                    "model": m.get("title"),

                    "dataset": d.get("title"),

                    "role": _slug(r.get("role")),

                    "paper": _paper_of(r, papers),

                    "evidence_entries": len(_evidence(r)),

                }

            )

        return out[:60]



    @agent.tool

    @_retry

    def query_objects(

        ctx: RunContext[KdbTools],

        class_iri: str,

        where: dict[str, str] | None = None,

        limit: int = 20,

    ) -> list[dict]:

        """Rows of a class's table (see list_classes), where maps column names to values the column must equal.

        Prefer find_results, find_trained_on and search_entities; evidence is left out here, use get_object."""

        rows = ctx.deps.query_objects(class_iri, where, min(limit, 50))

        return [

            {k: _cut(v, 200) if isinstance(v, str) else v for k, v in r.items() if k != "evidence"} for r in rows

        ]



    @agent.tool

    @_retry

    def get_object(ctx: RunContext[KdbTools], iri: str) -> dict | None:

        """The row with this iri, with its evidence entries as index, page and quote. Cite these indexes."""

        row = ctx.deps.get_object(iri)

        if row is None:

            return None

        out = {

            k: (_cut(v, 400) if isinstance(v, str) else v)

            for k, v in row.items()

            if k not in ("evidence", "type", "team")

        }

        out["evidence"] = [_brief(e, i) for i, e in enumerate(_evidence(row))][:40]

        return out



    @agent.output_validator

    def claims_cite_real_evidence(ctx: RunContext[KdbTools], answer: Answer) -> Answer:

        """Repair what can be repaired, drop what cannot, and retry only when no usable claim is left."""

        if not answer.answerable:

            answer.claims = []

            return answer

        kept: list[Claim] = []

        problems: list[str] = []

        for c in answer.claims:

            row = _resolve_row(ctx.deps, c.object)

            if row is None:

                problems.append(f"the row {c.object!r} does not exist")

                continue

            entries = _evidence(row)

            indexes = _fix_indexes(c.evidence, len(entries))

            if not indexes:

                problems.append(f"{row['iri']} has {len(entries)} evidence entries; cite one of them by index")

                continue

            if not c.text:

                problems.append(f"the claim on {row['iri']} has no text")

                continue

            kept.append(Claim(text=c.text, object=row["iri"], evidence=indexes))

        if not kept:

            detail = "; ".join(problems) or "there are no claims"

            raise ModelRetry(
                f"No claim could be used: {detail}. Copy each iri exactly as "
                "find_results, find_trained_on or search_entities returned it, "
                "and cite a valid evidence index from get_object."
            )

        answer.claims = kept
        return answer

    return agent

def answer(agent: Agent[KdbTools, Answer], ctx: Context, question: str) -> Answer:
    tools = KdbTools(ctx.root, ctx=ctx)

    result = agent.run_sync(
        question,
        deps=tools,
        usage_limits=UsageLimits(request_limit=12),
    )

    return result.output