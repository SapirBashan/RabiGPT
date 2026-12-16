"""Phase 2 (V7.2): SQLite Acquisition Database for Atomic, Resumable Multi-Source Ingestion."""

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("acquisition_db")


class AcquisitionDB:
    """Manages transactional per-document storage of raw API payloads, parsed records, and chunks."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        with self.conn:
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS catalog_units (
                    unit_id TEXT PRIMARY KEY,
                    work_id TEXT NOT NULL,
                    catalog_position TEXT,
                    raw_unit_json TEXT NOT NULL,
                    enumerated_at TEXT NOT NULL
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS raw_documents (
                    unit_id TEXT PRIMARY KEY,
                    work_id TEXT NOT NULL,
                    raw_view_json TEXT NOT NULL,
                    http_status INTEGER NOT NULL,
                    fetched_at TEXT NOT NULL
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS parsed_documents (
                    unit_id TEXT PRIMARY KEY,
                    collection TEXT NOT NULL,
                    document_type TEXT,
                    title TEXT,
                    volume TEXT,
                    printed_reference TEXT,
                    printed_page TEXT,
                    hebrew_date TEXT,
                    source_language TEXT,
                    original_text TEXT,
                    editorial_notes TEXT,
                    source_url TEXT,
                    credit TEXT,
                    licence TEXT,
                    rights TEXT,
                    machine_generated INTEGER,
                    ocr_engine TEXT,
                    extraction_status TEXT NOT NULL,
                    content_hash TEXT,
                    parsed_at TEXT NOT NULL
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    start_pos INTEGER NOT NULL,
                    end_pos INTEGER NOT NULL,
                    original TEXT NOT NULL,
                    source_hash TEXT NOT NULL,
                    language TEXT,
                    collection TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES parsed_documents(unit_id)
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS acquisition_failures (
                    unit_id TEXT PRIMARY KEY,
                    work_id TEXT NOT NULL,
                    error_type TEXT NOT NULL,
                    error_message TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    retry_count INTEGER DEFAULT 1
                )
            """)

    def insert_catalog_unit(self, it: Dict[str, Any], work_id: str):
        uid = it.get("id")
        if not uid:
            return
        pos = json.dumps(it.get("data", {}).get("position", []), ensure_ascii=False)
        raw = json.dumps(it, ensure_ascii=False)
        now = datetime.now().isoformat()
        with self.conn:
            self.conn.execute("""
                INSERT OR REPLACE INTO catalog_units (unit_id, work_id, catalog_position, raw_unit_json, enumerated_at)
                VALUES (?, ?, ?, ?, ?)
            """, (uid, work_id, pos, raw, now))

    def get_catalog_count(self) -> int:
        cur = self.conn.cursor()
        cur.execute("SELECT COUNT(*) FROM catalog_units")
        return cur.fetchone()[0]

    def get_all_catalog_ids(self) -> List[str]:
        cur = self.conn.cursor()
        cur.execute("SELECT unit_id FROM catalog_units ORDER BY rowid ASC")
        return [row[0] for row in cur.fetchall()]

    def is_raw_downloaded(self, unit_id: str) -> bool:
        cur = self.conn.cursor()
        cur.execute("SELECT 1 FROM raw_documents WHERE unit_id = ?", (unit_id,))
        return cur.fetchone() is not None

    def get_raw_view(self, unit_id: str) -> Optional[Dict[str, Any]]:
        cur = self.conn.cursor()
        cur.execute("SELECT raw_view_json FROM raw_documents WHERE unit_id = ?", (unit_id,))
        row = cur.fetchone()
        return json.loads(row[0]) if row else None

    def save_raw_document(self, unit_id: str, work_id: str, raw_view: Dict[str, Any], status_code: int = 200):
        now = datetime.now().isoformat()
        with self.conn:
            self.conn.execute("""
                INSERT OR REPLACE INTO raw_documents (unit_id, work_id, raw_view_json, http_status, fetched_at)
                VALUES (?, ?, ?, ?, ?)
            """, (unit_id, work_id, json.dumps(raw_view, ensure_ascii=False), status_code, now))

    def record_failure(self, unit_id: str, work_id: str, error_type: str, message: str):
        now = datetime.now().isoformat()
        with self.conn:
            self.conn.execute("""
                INSERT INTO acquisition_failures (unit_id, work_id, error_type, error_message, timestamp, retry_count)
                VALUES (?, ?, ?, ?, ?, 1)
                ON CONFLICT(unit_id) DO UPDATE SET
                    error_type = excluded.error_type,
                    error_message = excluded.error_message,
                    timestamp = excluded.timestamp,
                    retry_count = retry_count + 1
            """, (unit_id, work_id, error_type, message, now))

    def save_parsed_document_and_chunks(self, doc: Dict[str, Any], chunks: List[Dict[str, Any]]):
        now = datetime.now().isoformat()
        with self.conn:
            self.conn.execute("""
                INSERT OR REPLACE INTO parsed_documents (
                    unit_id, collection, document_type, title, volume, printed_reference,
                    printed_page, hebrew_date, source_language, original_text, editorial_notes,
                    source_url, credit, licence, rights, machine_generated, ocr_engine,
                    extraction_status, content_hash, parsed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                doc["id"], doc.get("collection", ""), doc.get("document_type", "document"),
                doc.get("title", ""), str(doc.get("volume") or ""), str(doc.get("printed_reference") or ""),
                str(doc.get("printed_page") or ""), str(doc.get("hebrew_date") or ""),
                doc.get("source_language", "he"), doc.get("original_text", ""), doc.get("editorial_notes", ""),
                doc.get("source_url", ""), doc.get("credit", ""), doc.get("licence", ""),
                doc.get("rights", ""), 1 if doc.get("machine_generated") else 0,
                doc.get("ocr_engine", ""), doc.get("extraction_status", "valid_extracted_text"),
                doc.get("content_hash", ""), now
            ))

            # Replace chunks for this document
            self.conn.execute("DELETE FROM document_chunks WHERE document_id = ?", (doc["id"],))
            for c in chunks:
                self.conn.execute("""
                    INSERT OR REPLACE INTO document_chunks (
                        chunk_id, document_id, start_pos, end_pos, original, source_hash, language, collection
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    c["chunk_id"], doc["id"], c["start"], c["end"], c["original"],
                    c["source_hash"], c.get("language", "he"), doc.get("collection", "")
                ))

            # Clear any resolved failure
            self.conn.execute("DELETE FROM acquisition_failures WHERE unit_id = ?", (doc["id"],))

    def get_statistics(self) -> Dict[str, int]:
        cur = self.conn.cursor()
        cur.execute("SELECT COUNT(*) FROM catalog_units")
        catalog_count = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM raw_documents")
        raw_count = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM parsed_documents WHERE original_text IS NOT NULL AND length(trim(original_text)) > 0")
        parsed_valid_count = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM parsed_documents WHERE extraction_status = 'empty_extraction'")
        empty_count = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM parsed_documents WHERE extraction_status = 'missing_text'")
        missing_count = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM document_chunks")
        chunks_count = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM acquisition_failures")
        failure_count = cur.fetchone()[0]

        return {
            "catalog_enumerated": catalog_count,
            "raw_payloads_cached": raw_count,
            "parsed_valid_documents": parsed_valid_count,
            "empty_extractions": empty_count,
            "missing_text_records": missing_count,
            "chunks_created": chunks_count,
            "unresolved_failures": failure_count
        }

    def sync_to_jsonl(self, originals_file: Path, chunks_file: Path):
        """Dumps SQLite database state atomically to originals.jsonl and chunks.jsonl."""
        cur = self.conn.cursor()
        cur.execute("""
            SELECT unit_id, collection, document_type, title, volume, printed_reference,
                   printed_page, hebrew_date, source_language, original_text, editorial_notes,
                   source_url, credit, licence, rights, machine_generated, ocr_engine,
                   extraction_status, content_hash
            FROM parsed_documents
            WHERE length(trim(original_text)) > 0
            ORDER BY rowid ASC
        """)
        rows = cur.fetchall()

        temp_orig = originals_file.with_suffix(".tmp")
        with open(temp_orig, "w", encoding="utf-8") as f:
            for r in rows:
                doc = {
                    "id": r[0],
                    "collection": r[1],
                    "document_type": r[2],
                    "title": r[3],
                    "volume": r[4],
                    "printed_reference": r[5],
                    "printed_page": r[6],
                    "hebrew_date": r[7],
                    "source_language": r[8],
                    "original_text": r[9],
                    "editorial_notes": r[10],
                    "source_url": r[11],
                    "credit": r[12],
                    "licence": r[13],
                    "rights": r[14],
                    "machine_generated": bool(r[15]),
                    "ocr_engine": r[16],
                    "extraction_status": r[17],
                    "content_hash": r[18]
                }
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
        temp_orig.replace(originals_file)

        cur.execute("""
            SELECT chunk_id, document_id, start_pos, end_pos, original, source_hash, language, collection
            FROM document_chunks
            ORDER BY rowid ASC
        """)
        c_rows = cur.fetchall()
        temp_chunks = chunks_file.with_suffix(".tmp")
        with open(temp_chunks, "w", encoding="utf-8") as f:
            for cr in c_rows:
                chunk = {
                    "chunk_id": cr[0],
                    "letter_id": cr[1],
                    "document_id": cr[1],
                    "start": cr[2],
                    "end": cr[3],
                    "original": cr[4],
                    "source_hash": cr[5],
                    "language": cr[6],
                    "collection": cr[7]
                }
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        temp_chunks.replace(chunks_file)

    def close(self):
        self.conn.close()
