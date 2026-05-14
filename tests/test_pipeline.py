# tests/test_pipeline.py
"""
TDD tests for pipeline.py — written before implementation (Red phase).
Run: pytest tests/test_pipeline.py -v
"""

import pytest
from unittest.mock import patch, MagicMock, call
from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_docs(n: int = 5) -> list:
    return [
        Document(
            page_content=f"chunk content {i}",
            metadata={"source": f"file{i}.txt", "page": i},
        )
        for i in range(n)
    ]


def _make_mock_llm(text: str = "mocked answer") -> MagicMock:
    mock = MagicMock()
    mock.return_value = {"choices": [{"text": text}]}
    return mock


def _make_mock_retriever(docs=None) -> MagicMock:
    mock = MagicMock()
    mock.invoke.return_value = docs if docs is not None else _make_docs(5)
    return mock


def _scored_docs(docs, base_score: float = 9.0) -> list:
    """Return (doc, score) list sorted descending — mirrors reranker output."""
    return [(doc, round(base_score - i, 2)) for i, doc in enumerate(docs)]


# ---------------------------------------------------------------------------
# Shared patch context for query_pipeline tests
# ---------------------------------------------------------------------------

TOP_K = 10  # matches RETRIEVAL_CONFIG["top_k"]
TOP_N = 3   # matches RERANKER_CONFIG["top_n"]


def _run_pipeline(question="What is RAG?", docs=None, llm_text="mocked answer",
                  history=None, reranker_enabled=True, n_docs=5):
    """Helper: run query_pipeline with mocked dependencies, return result dict."""
    from pipeline import query_pipeline

    if docs is None:
        docs = _make_docs(n_docs)

    mock_retriever = _make_mock_retriever(docs)
    mock_llm = _make_mock_llm(llm_text)
    scored = _scored_docs(docs)

    reranker_cfg = {"enabled": reranker_enabled, "model": "mock-ce", "top_n": TOP_N}
    obs_cfg = {"enabled": False, "db_path": ":memory:", "log_prompt": False}

    with patch("pipeline.rerank", return_value=scored) as mock_rerank, \
         patch("pipeline.RERANKER_CONFIG", reranker_cfg), \
         patch("pipeline.OBSERVABILITY_CONFIG", obs_cfg), \
         patch("observability.OBSERVABILITY_CONFIG", obs_cfg):
        result = query_pipeline(
            question, mock_retriever, mock_llm,
            "nemotron", history or []
        )

    return result, mock_rerank


# ---------------------------------------------------------------------------
# query_pipeline — return shape
# ---------------------------------------------------------------------------

class TestQueryPipelineShape:

    def test_returns_answer_string(self):
        result, _ = _run_pipeline(llm_text="the answer is 42")
        assert result["answer"] == "the answer is 42"

    def test_answer_is_stripped(self):
        result, _ = _run_pipeline(llm_text="  answer with spaces  ")
        assert result["answer"] == "answer with spaces"

    def test_context_contains_separator(self):
        result, _ = _run_pipeline()
        assert "---" in result["context"]

    def test_context_is_raw_text_not_tags(self):
        result, _ = _run_pipeline()
        assert "<|im_start|>" not in result["context"]
        assert "<extra_id_0>" not in result["context"]

    def test_prompt_is_non_empty_string(self):
        result, _ = _run_pipeline()
        assert isinstance(result["prompt"], str)
        assert len(result["prompt"]) > 0

    def test_sources_is_list_of_tuples_doc_float(self):
        result, _ = _run_pipeline()
        assert isinstance(result["sources"], list)
        for item in result["sources"]:
            doc, score = item
            assert isinstance(doc, Document)
            assert isinstance(score, float)

    def test_sources_length_equals_top_n(self):
        result, _ = _run_pipeline(n_docs=8)
        assert len(result["sources"]) == TOP_N

    def test_all_scored_includes_all_retrieved(self):
        docs = _make_docs(7)
        result, _ = _run_pipeline(docs=docs)
        assert len(result["all_scored"]) == len(docs)

    def test_timings_ms_has_all_keys(self):
        result, _ = _run_pipeline()
        assert set(result["timings_ms"].keys()) == {"retrieval", "rerank", "prompt", "llm"}

    def test_timings_ms_values_are_non_negative_floats(self):
        result, _ = _run_pipeline()
        for key, val in result["timings_ms"].items():
            assert isinstance(val, float), f"{key} timing should be float"
            assert val >= 0.0, f"{key} timing should be non-negative"

    def test_token_estimate_is_positive_int(self):
        result, _ = _run_pipeline()
        assert isinstance(result["token_estimate"], int)
        assert result["token_estimate"] > 0


# ---------------------------------------------------------------------------
# query_pipeline — reranker behaviour
# ---------------------------------------------------------------------------

class TestQueryPipelineReranker:

    def test_reranker_called_with_all_docs_when_enabled(self):
        docs = _make_docs(6)
        _, mock_rerank = _run_pipeline(docs=docs, reranker_enabled=True)
        mock_rerank.assert_called_once()
        call_args = mock_rerank.call_args
        assert call_args[1]["top_n"] == len(docs)  # top_n == all docs

    def test_reranker_not_called_when_disabled(self):
        _, mock_rerank = _run_pipeline(reranker_enabled=False)
        mock_rerank.assert_not_called()

    def test_all_scored_has_none_scores_when_reranker_disabled(self):
        result, _ = _run_pipeline(reranker_enabled=False)
        for _, score in result["all_scored"]:
            assert score is None

    def test_sources_top_n_are_first_n_of_all_scored(self):
        result, _ = _run_pipeline(reranker_enabled=True)
        # sources must be a prefix of all_scored
        assert result["sources"] == result["all_scored"][:TOP_N]

    def test_sources_scores_none_when_reranker_disabled(self):
        result, _ = _run_pipeline(reranker_enabled=False)
        for _, score in result["sources"]:
            assert score is None


# ---------------------------------------------------------------------------
# query_pipeline — empty / edge cases
# ---------------------------------------------------------------------------

class TestQueryPipelineEdgeCases:

    def test_empty_docs_returns_graceful_message(self):
        from pipeline import query_pipeline

        mock_retriever = _make_mock_retriever(docs=[])
        mock_llm = _make_mock_llm()
        obs_cfg = {"enabled": False, "db_path": ":memory:", "log_prompt": False}

        with patch("pipeline.rerank") as mock_rerank, \
             patch("pipeline.OBSERVABILITY_CONFIG", obs_cfg), \
             patch("observability.OBSERVABILITY_CONFIG", obs_cfg):
            result = query_pipeline("anything", mock_retriever, mock_llm, "nemotron", [])

        assert isinstance(result["answer"], str)
        assert len(result["answer"]) > 0
        mock_rerank.assert_not_called()

    def test_empty_docs_all_scored_is_empty_list(self):
        from pipeline import query_pipeline

        mock_retriever = _make_mock_retriever(docs=[])
        mock_llm = _make_mock_llm()
        obs_cfg = {"enabled": False, "db_path": ":memory:", "log_prompt": False}

        with patch("pipeline.rerank"), \
             patch("pipeline.OBSERVABILITY_CONFIG", obs_cfg), \
             patch("observability.OBSERVABILITY_CONFIG", obs_cfg):
            result = query_pipeline("anything", mock_retriever, mock_llm, "nemotron", [])

        assert result["all_scored"] == []
        assert result["sources"] == []

    def test_history_forwarded_to_build_prompt(self):
        from pipeline import query_pipeline

        docs = _make_docs(3)
        history = [("prev q", "prev a")]
        mock_retriever = _make_mock_retriever(docs)
        mock_llm = _make_mock_llm()
        scored = _scored_docs(docs)

        obs_cfg = {"enabled": False, "db_path": ":memory:", "log_prompt": False}
        with patch("pipeline.rerank", return_value=scored), \
             patch("pipeline.build_prompt", wraps=__import__("pipeline").build_prompt) as mock_bp, \
             patch("pipeline.RERANKER_CONFIG", {"enabled": True, "model": "x", "top_n": TOP_N}), \
             patch("pipeline.OBSERVABILITY_CONFIG", obs_cfg), \
             patch("observability.OBSERVABILITY_CONFIG", obs_cfg):
            query_pipeline("new question", mock_retriever, mock_llm, "nemotron", history)

        called_history = mock_bp.call_args[1].get("history") or mock_bp.call_args[0][3]
        assert ("prev q", "prev a") in called_history


# ---------------------------------------------------------------------------
# Observability isolation — pipeline tests must never write to real obs_traces.db
# ---------------------------------------------------------------------------

class TestObservabilityIsolation:

    def test_pipeline_does_not_write_to_real_db(self, tmp_path):
        """Patching pipeline.OBSERVABILITY_CONFIG is insufficient — log_trace reads
        observability.OBSERVABILITY_CONFIG from its own module. Both must be patched."""
        import sqlite3
        from pipeline import query_pipeline

        real_db = str(tmp_path / "should_stay_empty.db")
        obs_cfg = {"enabled": True, "db_path": real_db, "log_prompt": False}

        docs = _make_docs(3)
        scored = _scored_docs(docs)
        with patch("pipeline.rerank", return_value=scored), \
             patch("pipeline.RERANKER_CONFIG", {"enabled": True, "model": "x", "top_n": TOP_N}), \
             patch("pipeline.OBSERVABILITY_CONFIG", obs_cfg), \
             patch("observability.OBSERVABILITY_CONFIG", obs_cfg):
            query_pipeline("test q", _make_mock_retriever(docs), _make_mock_llm(), "nemotron", [])

        conn = sqlite3.connect(real_db)
        count = conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0]
        conn.close()
        assert count == 1   # written to the temp db, not the real one


# ---------------------------------------------------------------------------
# build_prompt — these live in pipeline.py now (import path changed from rag_query)
# ---------------------------------------------------------------------------

class TestBuildPromptInPipeline:

    def test_gemma_prompt_has_correct_tags(self):
        from pipeline import build_prompt
        prompt = build_prompt("gemma", "some context", "what is RAG?")
        assert "<start_of_turn>" in prompt
        assert "<end_of_turn>" in prompt

    def test_qwen_prompt_has_correct_tags(self):
        from pipeline import build_prompt
        prompt = build_prompt("qwen", "some context", "what is RAG?")
        assert "<|im_start|>" in prompt
        assert "<|im_end|>" in prompt

    def test_nemotron_prompt_has_correct_tags(self):
        from pipeline import build_prompt
        prompt = build_prompt("nemotron", "some context", "what is RAG?")
        assert "<extra_id_0>" in prompt
        assert "<extra_id_1>" in prompt

    def test_prompt_includes_context(self):
        from pipeline import build_prompt
        context = "RAG stands for Retrieval-Augmented Generation."
        prompt = build_prompt("nemotron", context, "what is RAG?")
        assert context in prompt

    def test_prompt_includes_question(self):
        from pipeline import build_prompt
        prompt = build_prompt("nemotron", "ctx", "what is RAG?")
        assert "what is RAG?" in prompt
