"""SQLite WAL database layer for portable archival indexing and review."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS pages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rel_path TEXT NOT NULL,
    frame_idx INTEGER NOT NULL DEFAULT 0,
    book_id TEXT NOT NULL,
    seq_index INTEGER NOT NULL,
    page_num INTEGER,
    scan_priority INTEGER NOT NULL DEFAULT 50,
    width INTEGER,
    height INTEGER,
    has_vertical_margin INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'pending',
    error_msg TEXT,
    page_type TEXT,
    folio_str TEXT,
    dates_str TEXT,
    margin_text TEXT,
    vertical_margin_text TEXT,
    raw_vlm_output TEXT,
    normalized_text TEXT,
    model_name TEXT,
    processing_ms INTEGER,
    updated_at TEXT,
    UNIQUE(rel_path, frame_idx)
);

CREATE INDEX IF NOT EXISTS idx_pages_book_seq ON pages(book_id, seq_index, frame_idx);
CREATE INDEX IF NOT EXISTS idx_pages_queue ON pages(status, scan_priority, book_id, seq_index, frame_idx);

CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    page_id INTEGER NOT NULL REFERENCES pages(id) ON DELETE CASCADE,
    entry_type TEXT NOT NULL DEFAULT 'registro',
    raw_span TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_entries_page_id ON entries(page_id);

CREATE TABLE IF NOT EXISTS verifications (
    page_id INTEGER PRIMARY KEY REFERENCES pages(id) ON DELETE CASCADE,
    highres_transcription TEXT,
    paleographic_notes TEXT,
    verified_at TEXT
);

CREATE TABLE IF NOT EXISTS reviews (
    page_id INTEGER PRIMARY KEY REFERENCES pages(id) ON DELETE CASCADE,
    verdict TEXT NOT NULL CHECK(verdict IN ('match', 'maybe', 'dismissed')),
    note TEXT NOT NULL DEFAULT '',
    updated_at TEXT
);
"""


class ArchiveDB:
    """Thread-safe-per-call SQLite WAL wrapper storing paths strictly relative to data_dir."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=10000;")
        return conn

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def upsert_discovered_pages(self, pages: Iterable[Any]) -> dict[str, int]:
        """Insert newly discovered pages and update ordering metadata without wiping transcriptions."""
        inserted = 0
        updated = 0
        now = _utc_now()
        with self.connect() as conn:
            for p in pages:
                rel_path = p.rel_path if hasattr(p, "rel_path") else p["rel_path"]
                frame_idx = p.frame_idx if hasattr(p, "frame_idx") else p.get("frame_idx", 0)
                book_id = p.book_id if hasattr(p, "book_id") else p["book_id"]
                seq_index = p.seq_index if hasattr(p, "seq_index") else p["seq_index"]
                page_num = p.page_num if hasattr(p, "page_num") else p.get("page_num")
                scan_priority = p.scan_priority if hasattr(p, "scan_priority") else p.get("scan_priority", 50)

                existing = conn.execute(
                    "SELECT id FROM pages WHERE rel_path = ? AND frame_idx = ?",
                    (rel_path, frame_idx),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO pages (
                            rel_path, frame_idx, book_id, seq_index, page_num,
                            scan_priority, status, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
                        """,
                        (rel_path, frame_idx, book_id, seq_index, page_num, scan_priority, now),
                    )
                    inserted += 1
                else:
                    conn.execute(
                        """
                        UPDATE pages
                        SET book_id = ?, seq_index = ?, page_num = ?, scan_priority = ?
                        WHERE id = ?
                        """,
                        (book_id, seq_index, page_num, scan_priority, existing["id"]),
                    )
                    updated += 1
        return {"inserted": inserted, "updated": updated}

    def get_pending_pages(
        self,
        limit: int | None = None,
        book_id: str | None = None,
        include_errors: bool = False,
        only_rel_paths: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        statuses = ("pending", "error") if include_errors else ("pending",)
        placeholders = ",".join("?" for _ in statuses)
        clauses = [f"status IN ({placeholders})"]
        params: list[Any] = list(statuses)

        if book_id:
            clauses.append("book_id = ?")
            params.append(book_id)
        if only_rel_paths:
            rp_placeholders = ",".join("?" for _ in only_rel_paths)
            clauses.append(f"rel_path IN ({rp_placeholders})")
            params.extend(only_rel_paths)

        sql = (
            f"SELECT * FROM pages WHERE {' AND '.join(clauses)} "
            "ORDER BY scan_priority ASC, book_id ASC, seq_index ASC, frame_idx ASC"
        )
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))

        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def mark_page_status(
        self,
        page_id: int,
        status: str,
        *,
        error_msg: str | None = None,
        width: int | None = None,
        height: int | None = None,
        has_vertical_margin: int | None = None,
        processing_ms: int | None = None,
    ) -> None:
        now = _utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE pages
                SET status = ?,
                    error_msg = ?,
                    width = COALESCE(?, width),
                    height = COALESCE(?, height),
                    has_vertical_margin = COALESCE(?, has_vertical_margin),
                    processing_ms = COALESCE(?, processing_ms),
                    updated_at = ?
                WHERE id = ?
                """,
                (status, error_msg, width, height, has_vertical_margin, processing_ms, now, page_id),
            )

    def save_page_extraction(
        self,
        page_id: int,
        *,
        width: int,
        height: int,
        has_vertical_margin: int,
        page_type: str,
        folio_str: str,
        dates_str: str,
        margin_text: str,
        vertical_margin_text: str,
        raw_vlm_output: str,
        normalized_text: str,
        model_name: str,
        processing_ms: int,
        entries: Sequence[tuple[str, str]] = (),
    ) -> None:
        now = _utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE pages
                SET width = ?,
                    height = ?,
                    has_vertical_margin = ?,
                    status = 'done',
                    error_msg = NULL,
                    page_type = ?,
                    folio_str = ?,
                    dates_str = ?,
                    margin_text = ?,
                    vertical_margin_text = ?,
                    raw_vlm_output = ?,
                    normalized_text = ?,
                    model_name = ?,
                    processing_ms = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    width,
                    height,
                    has_vertical_margin,
                    page_type,
                    folio_str,
                    dates_str,
                    margin_text,
                    vertical_margin_text,
                    raw_vlm_output,
                    normalized_text,
                    model_name,
                    processing_ms,
                    now,
                    page_id,
                ),
            )
            conn.execute("DELETE FROM entries WHERE page_id = ?", (page_id,))
            if entries:
                conn.executemany(
                    "INSERT INTO entries (page_id, entry_type, raw_span) VALUES (?, ?, ?)",
                    [(page_id, etype, span) for etype, span in entries if span.strip()],
                )

    def save_verification(
        self,
        page_id: int,
        highres_transcription: str,
        paleographic_notes: str,
    ) -> None:
        now = _utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO verifications (page_id, highres_transcription, paleographic_notes, verified_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(page_id) DO UPDATE SET
                    highres_transcription = excluded.highres_transcription,
                    paleographic_notes = excluded.paleographic_notes,
                    verified_at = excluded.verified_at
                """,
                (page_id, highres_transcription, paleographic_notes, now),
            )

    def set_review(self, page_id: int, verdict: str, note: str = "") -> dict[str, Any]:
        if verdict not in ("match", "maybe", "dismissed"):
            raise ValueError(f"Invalid verdict: {verdict}")
        now = _utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO reviews (page_id, verdict, note, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(page_id) DO UPDATE SET
                    verdict = excluded.verdict,
                    note = excluded.note,
                    updated_at = excluded.updated_at
                """,
                (page_id, verdict, note, now),
            )
        return {"page_id": page_id, "verdict": verdict, "note": note, "updated_at": now}

    def clear_review(self, page_id: int) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM reviews WHERE page_id = ?", (page_id,))

    def get_page(self, page_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT p.*,
                       v.highres_transcription, v.paleographic_notes, v.verified_at,
                       r.verdict AS review_verdict, r.note AS review_note, r.updated_at AS review_updated_at
                FROM pages p
                LEFT JOIN verifications v ON v.page_id = p.id
                LEFT JOIN reviews r ON r.page_id = p.id
                WHERE p.id = ?
                """,
                (page_id,),
            ).fetchone()
            if row is None:
                return None
            data = dict(row)
            entries = conn.execute(
                "SELECT id, entry_type, raw_span FROM entries WHERE page_id = ? ORDER BY id ASC",
                (page_id,),
            ).fetchall()
            data["entries"] = [dict(e) for e in entries]
            neighbors = self._get_neighbors_in_conn(conn, data["book_id"], data["seq_index"], data["frame_idx"], data["id"])
            data["prev_page_id"] = neighbors["prev_page_id"]
            data["next_page_id"] = neighbors["next_page_id"]
            return data

    def _get_neighbors_in_conn(
        self,
        conn: sqlite3.Connection,
        book_id: str,
        seq_index: int,
        frame_idx: int,
        page_id: int,
    ) -> dict[str, int | None]:
        prev_row = conn.execute(
            """
            SELECT id FROM pages
            WHERE book_id = ?
              AND (seq_index < ? OR (seq_index = ? AND frame_idx < ?))
            ORDER BY seq_index DESC, frame_idx DESC
            LIMIT 1
            """,
            (book_id, seq_index, seq_index, frame_idx),
        ).fetchone()
        next_row = conn.execute(
            """
            SELECT id FROM pages
            WHERE book_id = ?
              AND (seq_index > ? OR (seq_index = ? AND frame_idx > ?))
            ORDER BY seq_index ASC, frame_idx ASC
            LIMIT 1
            """,
            (book_id, seq_index, seq_index, frame_idx),
        ).fetchone()
        return {
            "prev_page_id": prev_row["id"] if prev_row else None,
            "next_page_id": next_row["id"] if next_row else None,
        }

    def get_page_by_rel_path(self, rel_path: str, frame_idx: int = 0) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT id FROM pages WHERE rel_path = ? AND frame_idx = ?",
                (rel_path, frame_idx),
            ).fetchone()
            if row is None:
                return None
        return self.get_page(row["id"])

    def get_done_pages_for_search(self) -> list[dict[str, Any]]:
        """Load all indexed pages along with their entries, verification, and review state."""
        with self.connect() as conn:
            pages = conn.execute(
                """
                SELECT p.*,
                       v.highres_transcription, v.paleographic_notes, v.verified_at,
                       r.verdict AS review_verdict, r.note AS review_note
                FROM pages p
                LEFT JOIN verifications v ON v.page_id = p.id
                LEFT JOIN reviews r ON r.page_id = p.id
                WHERE p.status = 'done'
                ORDER BY p.book_id ASC, p.seq_index ASC, p.frame_idx ASC
                """
            ).fetchall()
            page_dicts = [dict(r) for r in pages]
            entries_by_page: dict[int, list[dict[str, Any]]] = {}
            for erow in conn.execute("SELECT id, page_id, entry_type, raw_span FROM entries ORDER BY id ASC"):
                entries_by_page.setdefault(erow["page_id"], []).append(dict(erow))
            for p in page_dicts:
                p["entries"] = entries_by_page.get(p["id"], [])
            return page_dicts

    def list_pages(
        self,
        *,
        status: str | Sequence[str] | None = None,
        reviewed_only: bool = False,
        book_id: str | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            if isinstance(status, str):
                clauses.append("p.status = ?")
                params.append(status)
            else:
                ph = ",".join("?" for _ in status)
                clauses.append(f"p.status IN ({ph})")
                params.extend(status)
        if reviewed_only:
            clauses.append("r.verdict IS NOT NULL")
        if book_id:
            clauses.append("p.book_id = ?")
            params.append(book_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT p.*,
                   v.highres_transcription, v.paleographic_notes, v.verified_at,
                   r.verdict AS review_verdict, r.note AS review_note
            FROM pages p
            LEFT JOIN verifications v ON v.page_id = p.id
            LEFT JOIN reviews r ON r.page_id = p.id
            {where}
            ORDER BY p.book_id ASC, p.seq_index ASC, p.frame_idx ASC
            LIMIT ?
        """
        params.append(limit)
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def get_status_summary(self) -> dict[str, Any]:
        with self.connect() as conn:
            totals_rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM pages GROUP BY status"
            ).fetchall()
            counts = {
                "total": 0,
                "pending": 0,
                "done": 0,
                "corrupt": 0,
                "skipped_spine": 0,
                "error": 0,
            }
            for row in totals_rows:
                counts[row["status"]] = row["cnt"]
                counts["total"] += row["cnt"]

            books_rows = conn.execute(
                """
                SELECT book_id,
                       COUNT(*) AS total,
                       SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS done,
                       SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) AS pending,
                       SUM(CASE WHEN status = 'corrupt' THEN 1 ELSE 0 END) AS corrupt,
                       SUM(CASE WHEN status = 'skipped_spine' THEN 1 ELSE 0 END) AS skipped_spine,
                       SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS error,
                       SUM(CASE WHEN scan_priority = 10 THEN 1 ELSE 0 END) AS priority_pages
                FROM pages
                GROUP BY book_id
                ORDER BY book_id ASC
                """
            ).fetchall()

            review_rows = conn.execute(
                "SELECT verdict, COUNT(*) AS cnt FROM reviews GROUP BY verdict"
            ).fetchall()
            reviews = {"match": 0, "maybe": 0, "dismissed": 0}
            for row in review_rows:
                reviews[row["verdict"]] = row["cnt"]

            ver_count = conn.execute("SELECT COUNT(*) FROM verifications").fetchone()[0]

            return {
                "counts": counts,
                "books": [dict(r) for r in books_rows],
                "reviews": reviews,
                "verified_count": ver_count,
            }
