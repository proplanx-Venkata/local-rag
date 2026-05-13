# tests/test_reranker.py
"""
TDD tests for reranker.py and the reranking integration in rag_query.py.
Written BEFORE implementation (Red phase). Run: pytest tests/test_reranker.py -v
"""

import pytest
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_docs(n: int = 3) -> list:
    return [
        Document(page_content=f"chunk {i}", metadata={"source": f"doc{i}.txt"})
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Tests — reranker.rerank()
# ---------------------------------------------------------------------------

class TestRerank:

    def test_returns_same_number_of_chunks(self):
        """Output length must be ≤ input length."""
        docs = _make_docs(3)
        with patch("reranker.CrossEncoder") as mock_ce:
            mock_ce.return_value.predict.return_value = [0.5, 0.3, 0.1]
            from reranker import rerank
            result = rerank("what is the capital of France?", docs, top_n=3)
        assert len(result) <= len(docs)

    def test_returns_list_of_tuples_with_scores(self):
        """Each element must be a (Document, float) tuple."""
        docs = _make_docs(3)
        with patch("reranker.CrossEncoder") as mock_ce:
            mock_ce.return_value.predict.return_value = [0.5, 0.3, 0.1]
            from reranker import rerank
            result = rerank("query", docs, top_n=3)
        assert isinstance(result, list)
        for item in result:
            assert isinstance(item, tuple) and len(item) == 2
            assert isinstance(item[0], Document)

    def test_orders_by_score_descending(self):
        """Highest-scoring chunk must come first."""
        docs = _make_docs(3)
        with patch("reranker.CrossEncoder") as mock_ce:
            # Scores intentionally out of order: middle chunk is best
            mock_ce.return_value.predict.return_value = [0.1, 0.9, 0.5]
            from reranker import rerank
            result = rerank("query", docs, top_n=3)
        scores = [score for _, score in result]
        assert scores == sorted(scores, reverse=True)

    def test_single_chunk_does_not_crash(self):
        """One-chunk input must work without raising."""
        docs = _make_docs(1)
        with patch("reranker.CrossEncoder") as mock_ce:
            mock_ce.return_value.predict.return_value = [0.7]
            from reranker import rerank
            result = rerank("query", docs, top_n=1)
        assert len(result) == 1

    def test_empty_chunks_returns_empty_list(self):
        """Empty input must return [] without touching CrossEncoder."""
        with patch("reranker.CrossEncoder") as mock_ce:
            from reranker import rerank
            result = rerank("query", [], top_n=3)
        assert result == []
        mock_ce.assert_not_called()

    def test_score_is_float(self):
        """Score field must be Python float even if the model returns int/numpy."""
        docs = _make_docs(2)
        with patch("reranker.CrossEncoder") as mock_ce:
            mock_ce.return_value.predict.return_value = [1, 0]  # ints from mock
            from reranker import rerank
            result = rerank("query", docs, top_n=2)
        for _, score in result:
            assert isinstance(score, float), f"Expected float, got {type(score)}"

    def test_top_n_truncates_results(self):
        """Passing top_n=2 must return exactly 2 items from a 5-chunk pool."""
        docs = _make_docs(5)
        with patch("reranker.CrossEncoder") as mock_ce:
            mock_ce.return_value.predict.return_value = [0.9, 0.7, 0.5, 0.3, 0.1]
            from reranker import rerank
            result = rerank("query", docs, top_n=2)
        assert len(result) == 2

    def test_cross_encoder_instantiated_once_across_calls(self):
        """CrossEncoder must be loaded once and reused — not reloaded per call."""
        docs = _make_docs(3)
        # Patch the module-level cache to empty so this test is independent of order
        with patch("reranker._encoder_cache", {}):
            with patch("reranker.CrossEncoder") as mock_ce:
                mock_ce.return_value.predict.return_value = [0.5, 0.3, 0.1]
                from reranker import rerank
                rerank("query one", docs, top_n=3)
                rerank("query two", docs, top_n=3)
        # Constructor must have been called exactly once despite two rerank() calls
        assert mock_ce.call_count == 1, (
            f"CrossEncoder instantiated {mock_ce.call_count} times — "
            "should be 1 (cached after first load)"
        )

    def test_warm_up_populates_encoder_cache(self):
        """warm_up() must pre-load the encoder so the first query doesn't block."""
        with patch("reranker._encoder_cache", {}) as empty_cache:
            with patch("reranker.CrossEncoder") as mock_ce:
                from reranker import warm_up
                warm_up()
        mock_ce.assert_called_once()

    def test_disabled_flag_bypasses_reranker(self):
        """When RERANKER_CONFIG['enabled'] is False, rerank() must not be called.
        Covered fully by test_pipeline.py::TestQueryPipelineReranker — this test
        remains as a smoke-check that the pipeline respects the flag end-to-end."""
        from pipeline import query_pipeline
        from langchain_core.documents import Document
        docs = _make_docs(3)
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = docs
        mock_llm = MagicMock()
        mock_llm.return_value = {"choices": [{"text": "ans"}]}
        disabled_cfg = {"enabled": False, "model": "x", "top_n": 3}
        with patch("pipeline.rerank") as mock_rerank, \
             patch("pipeline.RERANKER_CONFIG", disabled_cfg):
            result = query_pipeline("query", mock_retriever, mock_llm, "nemotron", [])
        mock_rerank.assert_not_called()
        assert all(score is None for _, score in result["all_scored"])
