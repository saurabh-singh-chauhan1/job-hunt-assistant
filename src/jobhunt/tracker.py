"""Application Tracker: a small SQLite store of jobs you are pursuing."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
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

# Added in Phase 3; existing databases get them via a small migration.
EXTRA_COLUMNS = {
    "applied_on": "TEXT",       # YYYY-MM-DD
    "interview_at": "TEXT",     # local ISO datetime, e.g. 2026-12-05T15:30
    "interview_where": "TEXT",  # meeting link or address
    "contact_name": "TEXT",
    "contact_email": "TEXT",
    "follow_up_on": "TEXT",     # YYYY-MM-DD
}
FOLLOW_UP_AFTER_DAYS = 7
ACTIVE = ("applied", "interviewing")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Tracker:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)
            have = {r["name"] for r in c.execute("PRAGMA table_info(applications)")}
            for col, typ in EXTRA_COLUMNS.items():
                if col not in have:
                    c.execute(f"ALTER TABLE applications ADD COLUMN {col} {typ}")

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

    def set_status(self, job_id: str, status: str, notes: str | None = None, today: date | None = None) -> bool:
        """Changing to 'applied' records the date and schedules a follow-up reminder."""
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        today = today or date.today()
        with self._conn() as c:
            cur = c.execute(
                "UPDATE applications SET status = ?, notes = COALESCE(?, notes), updated_at = ? WHERE job_id = ?",
                (status, notes, _now(), job_id),
            )
            if status == "applied":
                c.execute("UPDATE applications SET applied_on = COALESCE(applied_on, ?), "
                          "follow_up_on = COALESCE(follow_up_on, ?) WHERE job_id = ?",
                          (today.isoformat(), (today + timedelta(days=FOLLOW_UP_AFTER_DAYS)).isoformat(), job_id))
            if status in ("offer", "rejected", "withdrawn"):
                c.execute("UPDATE applications SET follow_up_on = NULL WHERE job_id = ?", (job_id,))
            return cur.rowcount > 0

    def get(self, job_id: str) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM applications WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row else None

    def update(self, job_id: str, **fields) -> bool:
        """Set any of: notes, interview_at, interview_where, contact_name, contact_email, follow_up_on."""
        allowed = set(EXTRA_COLUMNS) | {"notes"}
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"Unknown tracker fields: {sorted(bad)}")
        if not fields:
            return False
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self._conn() as c:
            cur = c.execute(f"UPDATE applications SET {sets}, updated_at = ? WHERE job_id = ?",
                            (*fields.values(), _now(), job_id))
            return cur.rowcount > 0

    def due_follow_ups(self, today: date | None = None) -> list[dict]:
        """Active applications whose follow-up date has arrived."""
        today = (today or date.today()).isoformat()
        with self._conn() as c:
            rows = c.execute(
                f"SELECT * FROM applications WHERE follow_up_on IS NOT NULL AND follow_up_on <= ? "
                f"AND status IN ({','.join('?' * len(ACTIVE))}) ORDER BY follow_up_on",
                (today, *ACTIVE)).fetchall()
        return [dict(r) for r in rows]

    def upcoming_interviews(self, now: datetime | None = None) -> list[dict]:
        now_s = (now or datetime.now()).strftime("%Y-%m-%dT%H:%M")
        with self._conn() as c:
            rows = c.execute("SELECT * FROM applications WHERE interview_at IS NOT NULL AND interview_at >= ? "
                             "ORDER BY interview_at", (now_s,)).fetchall()
        return [dict(r) for r in rows]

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
