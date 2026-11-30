"""Application Tracker: a small SQLite store of jobs you are pursuing."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

STATUSES = ["saved", "applied", "interviewing", "offer", "rejected", "withdrawn"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS applications (
    job_id      TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    company     TEXT NOT NULL,
    url         TEXT,
    source      TEXT,
    status      TEXT NOT NULL DEFAULT 'saved',
    fit_score   INTEGER,
    notes       TEXT DEFAULT '',
    pack_dir    TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Tracker:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def upsert(self, *, job_id: str, title: str, company: str, url: str = "", source: str = "",
               fit_score: int | None = None, pack_dir: str | None = None, status: str | None = None) -> None:
        if status and status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        now = _now()
        with self._conn() as c:
            c.execute(
                """INSERT INTO applications (job_id, title, company, url, source, status, fit_score, pack_dir, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(job_id) DO UPDATE SET
                     fit_score = COALESCE(excluded.fit_score, fit_score),
                     pack_dir  = COALESCE(excluded.pack_dir, pack_dir),
                     status    = CASE WHEN ? IS NULL THEN status ELSE excluded.status END,
                     updated_at = excluded.updated_at""",
                (job_id, title, company, url, source, status or "saved", fit_score, pack_dir, now, now, status),
            )

    def set_status(self, job_id: str, status: str, notes: str | None = None) -> bool:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        with self._conn() as c:
            cur = c.execute(
                "UPDATE applications SET status = ?, notes = COALESCE(?, notes), updated_at = ? WHERE job_id = ?",
                (status, notes, _now(), job_id),
            )
            return cur.rowcount > 0

    def list(self, status: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM applications", ()
        if status:
            q, args = q + " WHERE status = ?", (status,)
        with self._conn() as c:
            return [dict(r) for r in c.execute(q + " ORDER BY updated_at DESC", args)]

    def stats(self) -> dict[str, int]:
        with self._conn() as c:
            rows = c.execute("SELECT status, COUNT(*) n FROM applications GROUP BY status").fetchall()
        return {s: 0 for s in STATUSES} | {r["status"]: r["n"] for r in rows}
