# observability.py
#
# PURPOSE: SQLite trace logger — records every RAG query for retrospective debugging.
# Production equivalent: LangSmith, Arize Phoenix, etc.  We replicate the same
# pattern locally with zero extra dependencies (sqlite3 is Python stdlib).
#
# Public interface:
#   init_db()    → create the traces table if it doesn't exist (call once at startup)
#   log_trace()  → insert one query record; returns the row id
#   get_traces() → return the most recent N traces as a list of dicts

import logging
import sqlite3
from datetime import datetime

from config import OBSERVABILITY_CONFIG

logger = logging.getLogger(__name__)

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS traces (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT,       -- ISO-8601: "2026-05-13T14:30:00"
    model       TEXT,       -- "nemotron" | "gemma" | "qwen"
    query       TEXT,       -- user's original question
    top_chunk   TEXT,       -- page_content of the highest-ranked retrieved chunk
    top_score   REAL,       -- reranker score of that chunk (NULL when reranker off)
    num_chunks  INTEGER,    -- how many chunks were passed to the LLM
    prompt      TEXT,       -- full formatted prompt (NULL when log_prompt=False)
    answer      TEXT,       -- LLM's generated answer
    latency_ms  REAL        -- total pipeline time in milliseconds
)
"""


def init_db() -> None:
    """Create the traces table if it doesn't exist. Safe to call multiple times."""
    with sqlite3.connect(OBSERVABILITY_CONFIG["db_path"]) as conn:
        conn.execute(_CREATE_TABLE)
        conn.commit()


def log_trace(
    query:             str,
    retrieved_chunks:  list,   # list of (Document, float|None) from query_pipeline
    prompt:            str,
    answer:            str,
    model:             str,
    latency_ms:        float,
) -> int:
    """
    Insert one query trace into the database.

    Returns the row id of the inserted record, or 0 if logging is disabled.
    Calls init_db() internally so it is safe to call without a prior init_db().
    """
    if not OBSERVABILITY_CONFIG["enabled"]:
        return 0

    top_chunk = retrieved_chunks[0][0].page_content if retrieved_chunks else None
    top_score = retrieved_chunks[0][1] if retrieved_chunks else None
    num_chunks = len(retrieved_chunks)
    stored_prompt = prompt if OBSERVABILITY_CONFIG["log_prompt"] else None
    timestamp = datetime.now().isoformat(timespec="seconds")

    init_db()   # CREATE TABLE IF NOT EXISTS — fast no-op when table already exists

    with sqlite3.connect(OBSERVABILITY_CONFIG["db_path"]) as conn:
        cursor = conn.execute(
            """INSERT INTO traces
               (timestamp, model, query, top_chunk, top_score,
                num_chunks, prompt, answer, latency_ms)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (timestamp, model, query, top_chunk, top_score,
             num_chunks, stored_prompt, answer, latency_ms),
        )
        conn.commit()
        row_id = cursor.lastrowid

    logger.debug("Trace logged: id=%d model=%s latency=%.0fms", row_id, model, latency_ms)
    return row_id


def get_traces(limit: int = 20, real_only: bool = True) -> list[dict]:
    """Return the most recent N traces as a list of dicts, newest first.

    real_only=True (default) excludes rows with latency_ms < 1000ms. Mock LLMs
    return in ~0.1ms; real LLM calls always take at least 1 second.
    """
    where = "WHERE latency_ms >= 1000" if real_only else ""
    with sqlite3.connect(OBSERVABILITY_CONFIG["db_path"]) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"SELECT * FROM traces {where} ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(row) for row in rows]


def get_trace_by_id(trace_id: int) -> dict | None:
    """Return a single trace by its id, or None if not found."""
    with sqlite3.connect(OBSERVABILITY_CONFIG["db_path"]) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM traces WHERE id = ?", (trace_id,)
        ).fetchone()
    return dict(row) if row else None
