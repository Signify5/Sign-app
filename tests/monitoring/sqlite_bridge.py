"""SQLite behind a line protocol, for the collector tests. Started by fake_d1.mjs; it is not a test itself.

Each input line is a JSON request {id, op, ...}; each output line is {id, ok, results | error}. Ops:
  query   {sql, params}           one statement, returns its rows
  script  {sql}                   several statements (used to load monitoring/schema.sql)
  batch   {stmts: [{sql, params}]} run in one transaction, like a D1 batch
Python's sqlite3 is the SQLite engine that D1 is built on, so these statements run the same way they would on D1.
"""
import json
import sqlite3
import sys

conn = sqlite3.connect(":memory:", isolation_level=None)


def rows(cur):
    if cur.description is None:
        return []
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def changes(cur):
    return cur.rowcount if cur.rowcount is not None and cur.rowcount >= 0 else 0


for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    rid = req["id"]
    try:
        op = req["op"]
        if op == "query":
            cur = conn.execute(req["sql"], req["params"])
            out = {"rows": rows(cur), "changes": changes(cur)}
        elif op == "script":
            conn.executescript(req["sql"])
            out = {"rows": [], "changes": 0}
        elif op == "batch":
            conn.execute("BEGIN")
            try:
                out_rows = []
                for st in req["stmts"]:
                    out_rows.append(rows(conn.execute(st["sql"], st["params"])))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            out = {"rows": out_rows, "changes": 0}
        else:
            raise ValueError("unknown op " + str(op))
        resp = {"id": rid, "ok": True, "results": out}
    except Exception as exc:  # report, keep serving
        resp = {"id": rid, "ok": False, "error": type(exc).__name__ + ": " + str(exc)}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
