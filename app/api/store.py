"""SQLite persistence for jobs, extraction results, and the review trail.

Standard library only (sqlite3). One file, WAL mode, a connection per
operation so the background worker and the web thread never share one.
No ORM, no migrations framework — three tables and honest SQL.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,             -- queued|processing|completed|failed
    filename TEXT,                    -- original upload name (display only)
    stored_path TEXT,
    document_id TEXT,
    failure_stage TEXT,
    failure_reason TEXT,
    timings_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    extraction_json TEXT NOT NULL,    -- ExtractedDocument (may be re-reviewed)
    routing_json TEXT,
    ocr_json TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL,
    field TEXT NOT NULL,
    action TEXT NOT NULL,             -- accept|correct
    original_status TEXT,
    original_value TEXT,
    original_raw TEXT,
    corrected_value TEXT,
    reviewer TEXT NOT NULL,
    comment TEXT,
    created_at TEXT NOT NULL,
    extraction_version TEXT,          -- documents.job_id reviewed (legacy: NULL)
    reviewed_state TEXT               -- exact reviewed field state JSON
);
CREATE INDEX IF NOT EXISTS idx_reviews_doc ON reviews(document_id);
"""

_REVIEW_ADDED_COLUMNS = {
    "extraction_version": "TEXT",
    "reviewed_state": "TEXT",
}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class JobStore:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(SCHEMA)
            existing = {
                row["name"] for row in conn.execute("PRAGMA table_info(reviews)")
            }
            for column, sql_type in _REVIEW_ADDED_COLUMNS.items():
                if column not in existing:
                    conn.execute(
                        f"ALTER TABLE reviews ADD COLUMN {column} {sql_type}"
                    )

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    # -- jobs ----------------------------------------------------------------

    def create_job(self, job_id: str, filename: str, stored_path: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO jobs (job_id, status, filename, stored_path, created_at, updated_at)"
                " VALUES (?, 'queued', ?, ?, ?, ?)",
                (job_id, filename, stored_path, _now(), _now()),
            )

    def set_job_status(
        self,
        job_id: str,
        status: str,
        *,
        document_id: str | None = None,
        failure_stage: str | None = None,
        failure_reason: str | None = None,
        timings: dict[str, float] | None = None,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE jobs SET status=?, document_id=?, failure_stage=?, failure_reason=?,"
                " timings_json=?, updated_at=? WHERE job_id=?",
                (
                    status,
                    document_id,
                    failure_stage,
                    failure_reason,
                    json.dumps(timings) if timings else None,
                    _now(),
                    job_id,
                ),
            )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        return dict(row) if row else None

    # -- documents -------------------------------------------------------------

    def save_document(
        self,
        document_id: str,
        job_id: str,
        extraction_json: str,
        routing: dict[str, Any] | None,
        ocr_json: str | None,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO documents (document_id, job_id, extraction_json, routing_json,"
                " ocr_json, created_at) VALUES (?,?,?,?,?,?)"
                " ON CONFLICT(document_id) DO UPDATE SET"
                " extraction_json=excluded.extraction_json,"
                " routing_json=excluded.routing_json,"
                " ocr_json=excluded.ocr_json,"
                " job_id=excluded.job_id",
                (document_id, job_id, extraction_json,
                 json.dumps(routing) if routing else None, ocr_json, _now()),
            )

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id=?", (document_id,)
            ).fetchone()
        return dict(row) if row else None

    def update_extraction(self, document_id: str, extraction_json: str) -> None:
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE documents SET extraction_json=? WHERE document_id=?",
                (extraction_json, document_id),
            )
            if cur.rowcount == 0:
                raise KeyError(document_id)

    def documents_by_decision(self, decision: str) -> list[dict[str, Any]]:
        """Documents whose stored routing decision matches (e.g. human_review)."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT document_id, job_id, routing_json, created_at FROM documents"
            ).fetchall()
        out = []
        for row in rows:
            routing = json.loads(row["routing_json"]) if row["routing_json"] else None
            if routing and routing.get("decision") == decision:
                out.append(
                    {
                        "document_id": row["document_id"],
                        "job_id": row["job_id"],
                        "reasons": routing.get("reasons", []),
                        "created_at": row["created_at"],
                    }
                )
        return sorted(out, key=lambda d: d["created_at"])

    # -- reviews -----------------------------------------------------------

    def add_reviews(self, entries: list[Any]) -> None:
        with self._conn() as conn:
            conn.executemany(
                "INSERT INTO reviews (document_id, field, action, original_status,"
                " original_value, original_raw, corrected_value, reviewer, comment,"
                " created_at, extraction_version, reviewed_state)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        e.document_id, e.field, e.action, e.original_status,
                        e.original_value, e.original_raw, e.corrected_value,
                        e.reviewer, e.comment, e.created_at,
                        getattr(e, "extraction_version", None),
                        getattr(e, "reviewed_state", None),
                    )
                    for e in entries
                ],
            )

    def get_reviews(self, document_id: str) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM reviews WHERE document_id=? ORDER BY id", (document_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def reviewed_document_ids(self) -> set[str]:
        with self._conn() as conn:
            rows = conn.execute("SELECT DISTINCT document_id FROM reviews").fetchall()
        return {r["document_id"] for r in rows}

    def reviews_for_extraction(
        self, document_id: str, extraction_version: str
    ) -> list[dict[str, Any]]:
        """Reviews bound to one extraction run (authoritative candidates)."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM reviews WHERE document_id=? AND extraction_version=?"
                " ORDER BY id",
                (document_id, extraction_version),
            ).fetchall()
        return [dict(r) for r in rows]

    def reviewed_fields(self, document_id: str) -> set[str]:
        """Fields with any persisted review row (audit view, not routing)."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT DISTINCT field FROM reviews WHERE document_id=?",
                (document_id,),
            ).fetchall()
        return {r["field"] for r in rows}
