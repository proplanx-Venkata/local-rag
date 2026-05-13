# tests/test_app.py
"""
TDD tests for app.py (Gradio UI) — written before implementation (Red phase).
Run: pytest tests/test_app.py -v

All heavy dependencies are mocked. Gradio itself is not started during tests —
we call query_fn and clear_fn directly as plain Python functions.
"""

import pytest
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TOP_N = 3
TOP_K = 5


def _make_docs(n: int = TOP_K) -> list:
    return [
        Document(
            page_content=f"chunk {i} about RAG systems",
            metadata={"source": f"doc{i}.pdf", "page": i},
        )
        for i in range(n)
    ]


def _scored(docs, enabled=True):
    """Return all_scored list matching pipeline.query_pipeline output format."""
    if enabled:
        return [(doc, round(9.0 - i * 1.5, 2)) for i, doc in enumerate(docs)]
    return [(doc, None) for doc in docs]


def _make_pipeline_result(docs=None, answer="test answer", enabled=True):
    """Return a dict matching pipeline.query_pipeline's return shape."""
    if docs is None:
        docs = _make_docs(TOP_K)
    all_scored = _scored(docs, enabled=enabled)
    sources = all_scored[:TOP_N]
    kept_docs = [d for d, _ in sources]
    context = "\n\n---\n\n".join(d.page_content for d in kept_docs)
    model_key = "nemotron"
    prompt = f"<extra_id_0>System\nCONTEXT:\n{context}\n\nQUESTION: q\n<extra_id_1>Assistant\n"
    return {
        "answer":         answer,
        "context":        context,
        "prompt":         prompt,
        "sources":        sources,
        "all_scored":     all_scored,
        "timings_ms":     {"retrieval": 50.0, "rerank": 80.0, "prompt": 1.0, "llm": 5000.0},
        "token_estimate": 420,
    }


def _stream_mock(pipeline_result):
    """Return a one-shot generator that yields the pipeline_result as a done=True dict."""
    def _gen(*args, **kwargs):
        r = dict(pipeline_result)
        r["partial_answer"] = r["answer"]
        r["done"] = True
        yield r
    return _gen


def _call_query_fn(question="What is RAG?", history=None, pipeline_result=None,
                   reranker_enabled=True, vector_count=1000):
    """Call app.query_fn with all heavy deps mocked. Returns the final 10-tuple."""
    import app as app_module

    if pipeline_result is None:
        pipeline_result = _make_pipeline_result(enabled=reranker_enabled)

    reranker_cfg = {
        "enabled": reranker_enabled,
        "model":   "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "top_n":   TOP_N,
    }
    models_dict = {
        "retriever":    MagicMock(),
        "llm":          MagicMock(),
        "model_key":    "nemotron",
        "vector_count": vector_count,
    }

    with patch.object(app_module, "_ready", True), \
         patch.object(app_module, "_models", models_dict), \
         patch.object(app_module, "_model_config_text", "model=nemotron | n_ctx=4096"), \
         patch("app.query_pipeline_stream", side_effect=_stream_mock(pipeline_result)), \
         patch("app.RERANKER_CONFIG", reranker_cfg):
        gen = app_module.query_fn(question, history or [])
        return list(gen)[-1]


# ---------------------------------------------------------------------------
# query_fn — return shape
# ---------------------------------------------------------------------------

class TestQueryFnShape:

    def test_returns_answer_string(self):
        result = _call_query_fn()
        assert result[0] == "test answer"

    def test_chatbot_is_list_of_role_content_dicts(self):
        result = _call_query_fn()
        chatbot = result[1]
        assert isinstance(chatbot, list)
        # one question + one answer = 2 dicts per turn
        assert len(chatbot) == 2
        assert chatbot[0]["role"] == "user"
        assert chatbot[1]["role"] == "assistant"

    def test_chatbot_contains_question_and_answer(self):
        result = _call_query_fn(question="What is RAG?")
        chatbot = result[1]
        assert chatbot[0]["content"] == "What is RAG?"
        assert chatbot[1]["content"] == "test answer"

    def test_history_state_is_updated(self):
        result = _call_query_fn()
        updated_history = result[2]
        assert len(updated_history) == 1
        assert updated_history[0] == ("What is RAG?", "test answer")

    def test_multi_turn_history_accumulates(self):
        prior = [("q1", "a1")]
        result = _call_query_fn(history=prior)
        # history_state grows by one tuple per turn
        assert len(result[2]) == 2
        assert result[2][0] == ("q1", "a1")
        assert result[2][1] == ("What is RAG?", "test answer")
        # chatbot has 2 dicts per turn = 4 total
        assert len(result[1]) == 4

    def test_narration_is_non_empty_string(self):
        result = _call_query_fn()
        assert isinstance(result[3], str)
        assert len(result[3]) > 0

    def test_narration_contains_seconds(self):
        result = _call_query_fn()
        assert "s." in result[3] or "s " in result[3]

    def test_narration_contains_vector_count(self):
        result = _call_query_fn(vector_count=8432)
        assert "8,432" in result[3] or "8432" in result[3]

    def test_sources_df_has_five_columns(self):
        result = _call_query_fn()
        sources_data = result[4]
        assert isinstance(sources_data, list)
        assert len(sources_data) > 0
        for row in sources_data:
            assert len(row) == 5

    def test_sources_df_row_count_equals_all_scored(self):
        result = _call_query_fn()
        assert len(result[4]) == TOP_K

    def test_sources_top_n_marked_yes(self):
        result = _call_query_fn()
        kept_rows = [row for row in result[4] if row[4] == "YES"]
        assert len(kept_rows) == TOP_N

    def test_sources_remaining_marked_dropped(self):
        result = _call_query_fn()
        dropped_rows = [row for row in result[4] if row[4] == "dropped"]
        assert len(dropped_rows) == TOP_K - TOP_N

    def test_context_contains_separator(self):
        result = _call_query_fn()
        assert "---" in result[5]

    def test_context_has_no_model_tags(self):
        result = _call_query_fn()
        assert "<|im_start|>" not in result[5]
        assert "<extra_id_0>" not in result[5]

    def test_timings_df_has_five_rows(self):
        result = _call_query_fn()
        timings = result[6]
        assert len(timings) == 5

    def test_timings_df_has_total_row(self):
        result = _call_query_fn()
        step_names = [row[0] for row in result[6]]
        assert "Total" in step_names

    def test_token_budget_contains_percentage(self):
        result = _call_query_fn()
        assert "%" in result[7]

    def test_model_config_text_is_string(self):
        result = _call_query_fn()
        assert isinstance(result[8], str)
        assert "nemotron" in result[8]

    def test_full_prompt_contains_model_tags(self):
        result = _call_query_fn()
        full_prompt = result[9]
        assert isinstance(full_prompt, str)
        assert len(full_prompt) > 0
        # nemotron prompt uses extra_id tags
        assert "<extra_id_0>" in full_prompt or "<extra_id_1>" in full_prompt


# ---------------------------------------------------------------------------
# query_fn — edge cases
# ---------------------------------------------------------------------------

class TestQueryFnEdgeCases:

    def test_empty_question_returns_early(self):
        import app as app_module
        with patch.object(app_module, "_ready", True), \
             patch.object(app_module, "_models", {"vector_count": 0}), \
             patch.object(app_module, "_model_config_text", ""), \
             patch("app.query_pipeline_stream") as mock_pipeline:
            result = list(app_module.query_fn("", []))[-1]
        mock_pipeline.assert_not_called()
        assert result[2] == []  # history unchanged

    def test_whitespace_only_question_returns_early(self):
        import app as app_module
        with patch.object(app_module, "_ready", True), \
             patch.object(app_module, "_models", {"vector_count": 0}), \
             patch.object(app_module, "_model_config_text", ""), \
             patch("app.query_pipeline_stream") as mock_pipeline:
            list(app_module.query_fn("   ", []))
        mock_pipeline.assert_not_called()

    def test_not_ready_returns_loading_message(self):
        import app as app_module
        with patch.object(app_module, "_ready", False), \
             patch.object(app_module, "_model_config_text", ""):
            result = list(app_module.query_fn("a question", []))[-1]
        assert "loading" in result[0].lower() or "wait" in result[0].lower()

    def test_not_ready_does_not_call_pipeline(self):
        import app as app_module
        with patch.object(app_module, "_ready", False), \
             patch.object(app_module, "_model_config_text", ""), \
             patch("app.query_pipeline_stream") as mock_pipeline:
            list(app_module.query_fn("a question", []))
        mock_pipeline.assert_not_called()


# ---------------------------------------------------------------------------
# query_fn — reranker off
# ---------------------------------------------------------------------------

class TestQueryFnRerankerOff:

    def test_reranker_off_narration_mentions_it(self):
        result = _call_query_fn(reranker_enabled=False)
        narration = result[3]
        assert "reranker off" in narration.lower() or "vector similarity" in narration.lower()

    def test_reranker_off_score_column_shows_na(self):
        result = _call_query_fn(reranker_enabled=False)
        for row in result[4]:
            assert "N/A" in str(row[3])


# ---------------------------------------------------------------------------
# clear_fn
# ---------------------------------------------------------------------------

class TestClearFn:

    def test_clear_resets_answer(self):
        import app as app_module
        with patch.object(app_module, "_model_config_text", "model=x"):
            result = app_module.clear_fn()
        assert result[0] == ""

    def test_clear_resets_chatbot(self):
        import app as app_module
        with patch.object(app_module, "_model_config_text", "model=x"):
            result = app_module.clear_fn()
        assert result[1] == []

    def test_clear_resets_history_state(self):
        import app as app_module
        with patch.object(app_module, "_model_config_text", "model=x"):
            result = app_module.clear_fn()
        assert result[2] == []

    def test_clear_resets_narration(self):
        import app as app_module
        with patch.object(app_module, "_model_config_text", "model=x"):
            result = app_module.clear_fn()
        assert result[3] == ""

    def test_clear_keeps_model_config(self):
        import app as app_module
        with patch.object(app_module, "_model_config_text", "model=nemotron"):
            result = app_module.clear_fn()
        assert result[8] == "model=nemotron"
