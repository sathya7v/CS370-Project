
import sys
from pathlib import Path
from kdbagent import lake as KL

c = KL.open_context(Path("kdb.toml"), Path("kdb"))
con = c.lake.con

try:
    # 1. Row counts
    print("== row counts ==")

    for t in ("papers", "models", "datasets", "trained_on",
              "results", "contested"):
        print(f"{t:12}", con.execute(
            f"SELECT count(*) FROM {t}"
        ).fetchone()[0])

    print("media       ",
          con.execute("SELECT count(*) FROM kdb.media").fetchone()[0])

    print("actions     ",
          con.execute("SELECT count(*) FROM kdb.action_log").fetchone()[0])

    # 2. Check number of distinct papers
    print("\n== paper count ==")

    print("Total papers:",
          con.execute("SELECT COUNT(*) FROM papers").fetchone()[0])

    # 3. List ingested papers
    print("\n== ingested papers ==")

    for r in con.execute("SELECT * FROM papers").fetchall():
        print(" ", r)

    # 4. Models
    print("\n== models ==")

    for r in con.execute(
        "SELECT title FROM models ORDER BY title"
    ).fetchall():
        print(" ", r[0])

    # 5. Results
    print("\n== results (first 15) ==")

    for r in con.execute("""
        SELECT m.title, r.metric, r.value, r.suite
        FROM results r
        JOIN models m ON m.iri = r.model
        ORDER BY m.title
        LIMIT 15
    """).fetchall():
        print(" ", r)

    # 6. Datasets
    print("\n== datasets ==")

    for r in con.execute("SELECT * FROM datasets").fetchall():
        print(" ", r)

    # 7. Trained on relationships
    print("\n== trained_on ==")

    for r in con.execute("SELECT * FROM trained_on").fetchall():
        print(" ", r)

    # 8. Inspect individual tables using command-line SQL
    if len(sys.argv) > 1:
        print("\n== custom SQL ==")

        for r in con.execute(sys.argv[1]).fetchall():
            print(" ", r)

finally:
    c.lake.close()
