"""Checks, verdicts and people's corrections, in one SQLite file on this computer."""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import threading
import time
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS checks (
  id TEXT PRIMARY KEY, place TEXT NOT NULL, filmed TEXT, created REAL NOT NULL, file TEXT NOT NULL,
  status TEXT NOT NULL, progress REAL NOT NULL DEFAULT 0, error TEXT, limit_kmh REAL,
  seconds REAL, level TEXT, headline TEXT, vehicles INTEGER, slow REAL, sample INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS incidents (
  check_id TEXT NOT NULL REFERENCES checks(id) ON DELETE CASCADE, n INTEGER NOT NULL, type TEXT NOT NULL,
  start REAL NOT NULL, confidence REAL NOT NULL, severity INTEGER NOT NULL, PRIMARY KEY (check_id, n));
CREATE TABLE IF NOT EXISTS feedback (
  check_id TEXT NOT NULL REFERENCES checks(id) ON DELETE CASCADE, n INTEGER NOT NULL, type TEXT NOT NULL,
  correct INTEGER NOT NULL, at REAL NOT NULL, PRIMARY KEY (check_id, n));
"""


class Store:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        (self.root / "checks").mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(self.root / "lab.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)
        # a check that was running when the app closed cannot still be running
        self._run("UPDATE checks SET status='failed', error='The app was closed before this finished. Run it again.' WHERE status IN ('waiting','working')")

    def _run(self, sql, args=()):
        with self.lock, self.db:
            return self.db.execute(sql, args)

    def _all(self, sql, args=()):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def folder(self, cid: str) -> Path:
        if not re.fullmatch(r"[a-z0-9]{4,32}", cid):  # ids become paths, so nothing else gets through
            raise KeyError(cid)
        return self.root / "checks" / cid

    def create(self, place, filmed, limit, suffix, sample=False, cid=None) -> dict:
        cid = cid or uuid.uuid4().hex[:10]
        self.folder(cid).mkdir(parents=True, exist_ok=True)
        self._run(
            "INSERT INTO checks (id, place, filmed, created, file, status, limit_kmh, sample) VALUES (?,?,?,?,?,?,?,?)",
            (cid, place, filmed, time.time(), "video" + suffix, "waiting", limit, int(sample)),
        )
        return self.get(cid)

    def get(self, cid: str) -> dict:
        rows = self._all("SELECT * FROM checks WHERE id=?", (cid,))
        if not rows:
            raise KeyError(cid)
        return rows[0]

    def update(self, cid: str, **kw):
        cols = ", ".join(f"{k}=?" for k in kw)
        self._run(f"UPDATE checks SET {cols} WHERE id=?", (*kw.values(), cid))

    def list(self) -> list[dict]:
        rows = self._all("SELECT * FROM checks ORDER BY created DESC")
        kinds = self._all("SELECT check_id, type, COUNT(*) AS n FROM incidents GROUP BY check_id, type")
        by: dict = {}
        for k in kinds:
            by.setdefault(k["check_id"], {})[k["type"]] = k["n"]
        for r in rows:
            r["kinds"] = by.get(r["id"], {})
        return rows

    def save_result(self, cid: str, result: dict):
        (self.folder(cid) / "result.json").write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
        with self.lock, self.db:
            self.db.execute("DELETE FROM incidents WHERE check_id=?", (cid,))
            self.db.execute("DELETE FROM feedback WHERE check_id=?", (cid,))  # incident numbers may have changed
            self.db.executemany(
                "INSERT INTO incidents VALUES (?,?,?,?,?,?)",
                [(cid, e["id"], e["type"], e["start"], e["confidence"], e["severity"]) for e in result["incidents"]],
            )
        n = sum(v for k, v in result["counts"].items() if k != "person")
        self.update(cid, status="done", progress=1.0, error=None, seconds=result["clip"]["seconds"], level=result["level"],
                    headline=result["headline"], vehicles=n, slow=result["flow"]["share_slow"], limit_kmh=result["limit"])  # fmt: skip

    def result(self, cid: str) -> dict:
        p = self.folder(cid) / "result.json"
        if not p.exists():
            raise KeyError(cid)
        out = json.loads(p.read_text(encoding="utf-8"))
        marks = {r["n"]: bool(r["correct"]) for r in self._all("SELECT n, correct FROM feedback WHERE check_id=?", (cid,))}
        for e in out["incidents"]:
            e["feedback"] = marks.get(e["id"])
        return out

    def feedback(self, cid: str, n: int, correct: bool | None):
        rows = self._all("SELECT type FROM incidents WHERE check_id=? AND n=?", (cid, n))
        if not rows:
            raise KeyError(n)
        if correct is None:
            self._run("DELETE FROM feedback WHERE check_id=? AND n=?", (cid, n))
        else:
            self._run("INSERT OR REPLACE INTO feedback VALUES (?,?,?,?,?)", (cid, n, rows[0]["type"], int(correct), time.time()))

    def feedback_summary(self) -> list[dict]:
        return self._all("SELECT type, SUM(correct) AS right, COUNT(*) AS total FROM feedback GROUP BY type ORDER BY total DESC")

    def delete(self, cid: str):
        self.get(cid)
        self._run("DELETE FROM checks WHERE id=?", (cid,))
        shutil.rmtree(self.folder(cid), ignore_errors=True)
