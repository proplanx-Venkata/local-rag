# tests/test_observability.py
"""
TDD tests for observability.py — written before implementation (Red phase).
Run: pytest tests/test_observability.py -v

All tests use pytest's tmp_path fixture to isolate each test's SQLite DB
from the real obs_traces.db and from each other.
"""

import sqlite3
import pytest
from unittest.mock import patch
from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_chunks(n: int = 3) -> list:
    """Return (Document, score) pairs — mirrors all_scored from query_pipeline."""
    return [
        (Document(page_content=f"chunk {i} text", metadata={"source": f"doc{i}.pdf"}),
         round(9.0 - i * 1.5, 2))
        for i in range(n)
    ]


def _cfg(tmp_path, enabled: bool = True, log_prompt: bool = True) -> dict:
    """Return an OBSERVABILITY_CONFIG dict pointing at a temp db."""
    return {
        "enabled":    enabled,
        "db_path":    str(tmp_path / "test_traces.db"),
        "log_prompt": log_prompt,
    }


def _log(obs_module, cfg, **kwargs) -> int:
    """Convenience: init + log one trace inside a single patch context."""
    defaults = dict(
        query="test query",
        retrieved_chunks=_make_chunks(),
        prompt="test prompt",
        answer="test answer",
        model="nemotron",
        latency_ms=1234.5,
    )
    defaults.update(kwargs)
    with patch("observability.OBSERVABILITY_CONFIG", cfg):
        obs_module.init_db()
        return obs_module.log_trace(**defaults)


# ---------------------------------------------------------------------------
# init_db
# ---------------------------------------------------------------------------

class TestInitDb:

    def test_init_db_creates_traces_table(self, tmp_path):
        import observability
        cfg = _cfg(tmp_path)
        with patch("observability.OBSERVABILITY_CONFIG", cfg):
            observability.init_db()
        conn = sqlite3.connect(cfg["db_path"])
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()]
        conn.close()
        assert "traces" in tables

    def test_init_db_is_idempotent(self, tmp_path):
        """Calling init_db twice must not raise."""
        import observability
        cfg = _cfg(tmp_path)
        with patch("observability.OBSERVABILITY_CONFIG", cfg):
            observability.init_db()
            observability.init_db()   # second call must not crash


# ---------------------------------------------------------------------------
# log_trace — return value and stored data
# ---------------------------------------------------------------------------

class TestLogTrace:

    def test_log_trace_returns_integer_id(self, tmp_path):
        import observability
        row_id = _log(observability, _cfg(tmp_path))
        assert isinstance(row_id, int)
        assert row_id > 0

    def test_log_trace_stores_query_and_answer(self, tmp_path):
        import observability
        cfg = _cfg(tmp_path)
        _log(observability, cfg, query="my question", answer="my answer")
        conn = sqlite3.connect(cfg["db_path"])
        row = conn.execute("SELECT query, answer FROM traces").fetchone()
        conn.close()
        assert row[0] == "my question"
        assert row[1] == "my answer"

    def test_log_trace_stores_latency(self, tmp_path):
        import observability
        cfg = _cfg(tmp_path)
        _log(observability, cfg, latency_ms=999.9)
        conn = sqlite3.connect(cfg["db_path"])
        val = conn.execute("SELECT latency_ms FROM traces").fetchone()[0]
        conn.close()
        assert isinstance(val, float)
        assert abs(val - 999.9) < 0.01

    def test_log_trace_stores_top_chunk_and_score(self, tmp_path):
        import observability
        cfg = _cfg(tmp_path)
        chunks = _make_chunks(3)
        _log(observability, cfg, retrieved_chunks=chunks)
        conn = sqlite3.connect(cfg["db_path"])
        row = conn.execute("SELECT top_chunk, top_score FROM traces").fetchone()
        conn.close()
        assert row[0] == chunks[0][0].page_content
        assert abs(row[1] - chunks[0][1]) < 0.01

    def test_log_trace_stores_num_chunks(self, tmp_path):
        import observability
        cfg = _cfg(tmp_path)
        _log(observability, cfg, retrieved_chunks=_make_chunks(5))
        conn = sqlite3.connect(cfg["db_path"])
        val = conn.execute("SELECT num_chunks FROM traces").fetchone()[0]
        conn.close()
        assert val == 5

    def test_log_prompt_false_stores_null_prompt(self, tmp_path):
        import observability
        cfg = _cfg(tmp_path, log_prompt=False)
        _log(observability, cfg, prompt="secret prompt text")
        conn = sqlite3.connect(cfg["db_path"])
        val = conn.execute("SELECT prompt FROM traces").fetchone()[0]
        conn.close()
        assert val is None

    def test_log_prompt_true_stores_prompt(self, tmp_path):
        import observability
        cfg = _cfg(tmp_path, log_prompt=True)
        _log(observability, cfg, prompt="stored prompt text")
        conn = sqlite3.connect(cfg["db_path"])
        val = conn.execute("SELECT prompt FROM traces").fetchone()[0]
        conn.close()
        assert val == "stored prompt text"

    def test_disabled_flag_skips_logging(self, tmp_path):
        import observability
        cfg = _cfg(tmp_path, enabled=False)
        with patch("observability.OBSERVABILITY_CONFIG", cfg):
            observability.init_db()
            observability.log_trace(
                query="q", retrieved_chunks=_make_chunks(),
                prompt="p", answer="a", model="nemotron", latency_ms=15000.0,
            )
        conn = sqlite3.connect(cfg["db_path"])
        count = conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0]
        conn.close()
        assert count == 0

    def test_none_score_stored_as_null(self, tmp_path):
        """Reranker-off path: scores are None — must store NULL, not crash."""
        import observability
        cfg = _cfg(tmp_path)
        chunks_no_score = [
            (Document(page_content="text", metadata={}), None)
        ]
        _log(observability, cfg, retrieved_chunks=chunks_no_score)
        conn = sqlite3.connect(cfg["db_path"])
        val = conn.execute("SELECT top_score FROM traces").fetchone()[0]
        conn.close()
        assert val is None


# ---------------------------------------------------------------------------
# get_traces
# ---------------------------------------------------------------------------

class TestGetTraces:

    def test_get_traces_returns_list_of_dicts(self, tmp_path):
        import observability
        cfg = _cfg(tmp_path)
        with patch("observability.OBSERVABILITY_CONFIG", cfg):
            observability.init_db()
            observability.log_trace(
                query="q", retrieved_chunks=_make_chunks(),
                prompt="p", answer="a", model="nemotron", latency_ms=15000.0,
            )
            traces = observability.get_traces()
        assert isinstance(traces, list)
        assert len(traces) == 1
        assert isinstance(traces[0], dict)

    def test_get_traces_respects_limit(self, tmp_path):
        import observability
        cfg = _cfg(tmp_path)
        with patch("observability.OBSERVABILITY_CONFIG", cfg):
            observability.init_db()
            for i in range(5):
                observability.log_trace(
                    query=f"question {i}", retrieved_chunks=_make_chunks(),
                    prompt="p", answer=f"answer {i}", model="nemotron", latency_ms=15000.0,
                )
            traces = observability.get_traces(limit=3)
        assert len(traces) == 3

    def test_get_traces_returns_most_recent_first(self, tmp_path):
        import observability
        cfg = _cfg(tmp_path)
        with patch("observability.OBSERVABILITY_CONFIG", cfg):
            observability.init_db()
            for i in range(3):
                observability.log_trace(
                    query=f"q{i}", retrieved_chunks=_make_chunks(),
                    prompt="p", answer=f"a{i}", model="nemotron", latency_ms=15000.0,
                )
            traces = observability.get_traces(limit=3)
        # Most recent query inserted last → should appear first
        assert traces[0]["query"] == "q2"
        assert traces[-1]["query"] == "q0"

    def test_get_traces_excludes_sub_second_latency_by_default(self, tmp_path):
        """Default behaviour must hide test-generated rows (latency_ms < 1000).
        Mock LLMs return in ~0.1ms; real LLM calls always take >= 1 second."""
        import observability
        cfg = _cfg(tmp_path)
        with patch("observability.OBSERVABILITY_CONFIG", cfg):
            observability.init_db()
            observability.log_trace(
                query="real q", retrieved_chunks=_make_chunks(),
                prompt="p", answer="real answer", model="nemotron", latency_ms=15000.0,
            )
            observability.log_trace(
                query="test q", retrieved_chunks=_make_chunks(),
                prompt="p", answer="mocked answer", model="nemotron", latency_ms=0.1,
            )
            traces = observability.get_traces()
        assert len(traces) == 1
        assert traces[0]["query"] == "real q"

    def test_get_traces_all_includes_sub_second_rows(self, tmp_path):
        """Passing real_only=False must return every row including test rows."""
        import observability
        cfg = _cfg(tmp_path)
        with patch("observability.OBSERVABILITY_CONFIG", cfg):
            observability.init_db()
            observability.log_trace(
                query="real q", retrieved_chunks=_make_chunks(),
                prompt="p", answer="real answer", model="nemotron", latency_ms=15000.0,
            )
            observability.log_trace(
                query="test q", retrieved_chunks=_make_chunks(),
                prompt="p", answer="mocked answer", model="nemotron", latency_ms=0.1,
            )
            traces = observability.get_traces(real_only=False)
        assert len(traces) == 2

    def test_get_traces_dict_has_expected_keys(self, tmp_path):
        import observability
        cfg = _cfg(tmp_path)
        with patch("observability.OBSERVABILITY_CONFIG", cfg):
            observability.init_db()
            observability.log_trace(
                query="q", retrieved_chunks=_make_chunks(),
                prompt="p", answer="a", model="nemotron", latency_ms=15000.0,
            )
            traces = observability.get_traces()
        expected_keys = {"id", "timestamp", "model", "query", "top_chunk",
                         "top_score", "num_chunks", "prompt", "answer", "latency_ms"}
        assert expected_keys.issubset(traces[0].keys())


# ---------------------------------------------------------------------------
# get_trace_by_id
# ---------------------------------------------------------------------------

class TestGetTraceById:

    def test_returns_dict_for_existing_id(self, tmp_path):
        import observability
        cfg = _cfg(tmp_path)
        row_id = _log(observability, cfg, query="find me", answer="found")
        with patch("observability.OBSERVABILITY_CONFIG", cfg):
            result = observability.get_trace_by_id(row_id)
        assert isinstance(result, dict)
        assert result["query"] == "find me"
        assert result["answer"] == "found"

    def test_returns_none_for_missing_id(self, tmp_path):
        import observability
        cfg = _cfg(tmp_path)
        with patch("observability.OBSERVABILITY_CONFIG", cfg):
            observability.init_db()
            result = observability.get_trace_by_id(9999)
        assert result is None

    def test_returned_dict_has_all_columns(self, tmp_path):
        import observability
        cfg = _cfg(tmp_path)
        row_id = _log(observability, cfg)
        with patch("observability.OBSERVABILITY_CONFIG", cfg):
            result = observability.get_trace_by_id(row_id)
        expected_keys = {"id", "timestamp", "model", "query", "top_chunk",
                         "top_score", "num_chunks", "prompt", "answer", "latency_ms"}
        assert expected_keys.issubset(result.keys())

    def test_full_content_not_truncated(self, tmp_path):
        """get_trace_by_id must return the complete answer, not a snippet."""
        import observability
        long_answer = "word " * 200   # 1000 chars — far beyond any display truncation
        cfg = _cfg(tmp_path)
        row_id = _log(observability, cfg, answer=long_answer)
        with patch("observability.OBSERVABILITY_CONFIG", cfg):
            result = observability.get_trace_by_id(row_id)
        assert result["answer"] == long_answer
