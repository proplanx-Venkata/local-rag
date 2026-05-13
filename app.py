# app.py
#
# PURPOSE: Gradio web UI for the Local RAG system.
# All pipeline logic lives in pipeline.py — this file only builds the UI
# and maps query results to Gradio component outputs.
#
# USAGE:
#   python app.py
#   → opens http://127.0.0.1:7860 in your browser
#
# To change the model, update ACTIVE_MODEL in config.py and restart.

import sys

from config import (
    ACTIVE_MODEL, AVAILABLE_MODELS, GPU_LAYERS_PER_MODEL,
    LLM_CONFIG, EMBED_MODEL, RETRIEVAL_CONFIG, RERANKER_CONFIG, HISTORY_TURNS,
)
from pipeline import load_models, query_pipeline, query_pipeline_stream
from observability import init_db

import gradio as gr

# =============================================================================
# MODULE-LEVEL STATE  (populated once by load_models() at startup)
# =============================================================================

_models: dict = {}
_ready: bool = False
_model_config_text: str = ""   # assembled once at startup, static per session


# =============================================================================
# HELPERS
# =============================================================================

def _build_model_config_text(model_key: str) -> str:
    """Assemble the static model-config summary shown in the Diagnostic accordion."""
    model_file = AVAILABLE_MODELS[model_key].replace("\\", "/").split("/")[-1]
    reranker_status = "enabled" if RERANKER_CONFIG["enabled"] else "disabled"
    return (
        f"Active model    : {model_key}  ({model_file})\n"
        f"Context window  : {LLM_CONFIG['n_ctx']} tokens\n"
        f"CPU threads     : {LLM_CONFIG['n_threads']}\n"
        f"GPU layers      : {GPU_LAYERS_PER_MODEL[model_key]}  (Vulkan / Intel Iris Plus)\n"
        f"Temperature     : {LLM_CONFIG['temperature']}  (low = more factual)\n"
        f"Max new tokens  : {LLM_CONFIG['max_tokens']}\n"
        f"---\n"
        f"Embedding model : {EMBED_MODEL}\n"
        f"Retrieval top-k : {RETRIEVAL_CONFIG['top_k']} candidates\n"
        f"Reranker        : {reranker_status}  →  {RERANKER_CONFIG['model']}\n"
        f"Reranker top-n  : {RERANKER_CONFIG['top_n']} chunks passed to LLM\n"
        f"Chunk size      : {RETRIEVAL_CONFIG['chunk_size']} chars  "
        f"(overlap: {RETRIEVAL_CONFIG['chunk_overlap']})\n"
        f"History turns   : {HISTORY_TURNS}"
    )


def _build_narration(result: dict, vector_count: int, reranker_enabled: bool) -> str:
    """One plain-English sentence summarising what the pipeline just did."""
    top_n      = RERANKER_CONFIG["top_n"]
    all_scored = result["all_scored"]
    timings    = result["timings_ms"]
    total_ms   = sum(timings.values())
    token_est  = result["token_estimate"]

    retr_count = len(all_scored)
    top_score  = all_scored[0][1] if all_scored and all_scored[0][1] is not None else None

    if reranker_enabled and top_score is not None:
        return (
            f"Searched {vector_count:,} vectors, retrieved {retr_count} chunks, "
            f"reranker kept {top_n} (top score: {top_score:.2f}), "
            f"built a ~{token_est:,}-token prompt, "
            f"answered in {total_ms / 1000:.1f}s."
        )
    return (
        f"Searched {vector_count:,} vectors, retrieved {retr_count} chunks, "
        f"reranker off — used top {top_n} by vector similarity, "
        f"built a ~{token_est:,}-token prompt, "
        f"answered in {total_ms / 1000:.1f}s."
    )


def _build_sources_data(result: dict) -> list[list]:
    """Build rows for the Sources dataframe: [#, Source, Page, Score, Kept?]"""
    kept_ids = {id(doc) for doc, _ in result["sources"]}
    rows = []
    for i, (doc, score) in enumerate(result["all_scored"], 1):
        src        = doc.metadata.get("source", "unknown")
        breadcrumb = doc.metadata.get("path_context", "")
        filename   = src.replace("\\", "/").split("/")[-1]
        label      = f"{breadcrumb} › {filename}" if breadcrumb else filename
        raw_page   = doc.metadata.get("page", "")
        page_str   = str(int(raw_page) + 1) if raw_page != "" else "—"
        score_str  = f"{score:.2f}" if score is not None else "N/A (reranker off)"
        kept       = "YES" if id(doc) in kept_ids else "dropped"
        rows.append([i, label, page_str, score_str, kept])
    return rows


def _build_timings_data(timings_ms: dict) -> list[list]:
    """Build rows for the Timings dataframe: [Step, ms]"""
    total = sum(timings_ms.values())
    return [
        ["Embedding + Retrieval", round(timings_ms["retrieval"])],
        ["Reranking",             round(timings_ms["rerank"])],
        ["Prompt Assembly",       round(timings_ms["prompt"])],
        ["LLM Generation",        round(timings_ms["llm"])],
        ["Total",                 round(total)],
    ]


def _build_token_budget_text(token_estimate: int) -> str:
    n_ctx     = LLM_CONFIG["n_ctx"]
    max_tok   = LLM_CONFIG["max_tokens"]
    pct       = round(token_estimate / n_ctx * 100)
    headroom  = max(n_ctx - token_estimate - max_tok, 0)
    return (
        f"Estimated prompt tokens : {token_estimate:,}\n"
        f"Context window limit    : {n_ctx:,}\n"
        f"Budget used             : {pct}%\n"
        f"Max new tokens (config) : {max_tok:,}\n"
        f"Remaining headroom      : {headroom:,} tokens"
    )


# =============================================================================
# GRADIO FUNCTIONS
# =============================================================================

# Return positions (index in the 10-tuple):
#   0  answer_text
#   1  chatbot_messages  [[user, bot], ...]
#   2  history_state     updated list of (q, a) tuples
#   3  narration_text
#   4  sources_data      list[list] for gr.Dataframe
#   5  context_text      raw chunks
#   6  timings_data      list[list] for gr.Dataframe
#   7  token_budget_text
#   8  model_config_text (static)
#   9  full_prompt_text

def query_fn(question: str, history_state: list):
    """
    Streaming generator for one user question.

    Yields the 10-tuple progressively:
      - First yield after retrieval:  sources + context visible, answer empty
      - Each token yield:             answer box fills token by token
      - Final yield (done=True):      timings + narration complete
    """
    if not _ready:
        yield ("Models still loading — please wait a moment...",
               [], history_state, "", [], "", [], "", _model_config_text, "")
        return

    if not question.strip():
        chatbot = []
        for q, a in history_state:
            chatbot.append({"role": "user",      "content": q})
            chatbot.append({"role": "assistant", "content": a})
        yield ("", chatbot, history_state, "", [], "", [], "",
               _model_config_text, "")
        return

    vector_count = _models.get("vector_count", 0)

    for result in query_pipeline_stream(
        question,
        _models["retriever"],
        _models["llm"],
        _models["model_key"],
        history_state,
    ):
        partial  = result["partial_answer"]
        is_done  = result["done"]

        # Build chatbot with the current (possibly partial) answer
        chatbot: list = []
        for q, a in history_state:
            chatbot.append({"role": "user",      "content": q})
            chatbot.append({"role": "assistant", "content": a})
        chatbot.append({"role": "user",      "content": question})
        chatbot.append({"role": "assistant", "content": partial})

        sources_data = _build_sources_data(result) if result["all_scored"] else []

        if is_done:
            answer          = result["answer"]
            updated_history = history_state + [(question, answer)]
            # Rebuild chatbot with history already including this turn
            chatbot = []
            for q, a in updated_history:
                chatbot.append({"role": "user",      "content": q})
                chatbot.append({"role": "assistant", "content": a})
            narration    = _build_narration(result, vector_count, RERANKER_CONFIG["enabled"])
            timings_data = _build_timings_data(result["timings_ms"])
            token_budget = _build_token_budget_text(result["token_estimate"])
            yield (
                answer,
                chatbot,
                updated_history,
                narration,
                sources_data,
                result["context"],
                timings_data,
                token_budget,
                _model_config_text,
                result["prompt"],
            )
        else:
            # Intermediate yield: show sources + partial answer; timings not ready yet
            yield (
                partial,
                chatbot,
                history_state,
                "",
                sources_data,
                result["context"],
                [],
                "",
                _model_config_text,
                result["prompt"],
            )


def clear_fn() -> tuple:
    """Reset all outputs and conversation history."""
    return ("", [], [], "", [], "", [], "", _model_config_text, "")


# =============================================================================
# GRADIO UI LAYOUT
# =============================================================================

def build_ui() -> gr.Blocks:
    css = """
    #answer-box {
        min-height: 300px;
        max-height: 520px;
        overflow-y: auto;
        border: 1px solid var(--border-color-primary, #e0e0e0);
        border-radius: 6px;
        padding: 12px 16px;
        background: var(--background-fill-primary, #fff);
    }
    #answer-box .prose { max-width: none; }
    """
    with gr.Blocks(title="Local RAG Explorer", theme=gr.themes.Soft(), css=css) as demo:

        gr.Markdown("# Local RAG Explorer")
        gr.Markdown(
            f"Model: **{ACTIVE_MODEL}** "
            f"&nbsp;·&nbsp; to switch models, edit `ACTIVE_MODEL` in `config.py` and restart"
        )

        history_state = gr.State(value=[])

        # ------------------------------------------------------------------
        # TOP ROW — input/output (left) + conversation history (right)
        # ------------------------------------------------------------------
        with gr.Row():
            with gr.Column(scale=2):
                question_box = gr.Textbox(
                    label="Your Question",
                    lines=3,
                    placeholder="Ask anything about your indexed documents…",
                )
                with gr.Row():
                    ask_btn   = gr.Button("Ask",   variant="primary")
                    clear_btn = gr.Button("Clear", variant="secondary")

                gr.Markdown("**Answer**")
                answer_box = gr.Markdown(
                    value="",
                    elem_id="answer-box",
                )
                narration_box = gr.Textbox(
                    label="What just happened",
                    lines=2,
                    max_lines=3,
                    interactive=False,
                )

            with gr.Column(scale=1):
                chatbot = gr.Chatbot(
                    label="Conversation",
                    height=500,
                    type="messages",
                    allow_tags=False,
                )

        # ------------------------------------------------------------------
        # SOURCES ACCORDION  (open by default — most immediately useful)
        # ------------------------------------------------------------------
        with gr.Accordion("Sources", open=True):
            sources_df = gr.Dataframe(
                headers=["#", "Source", "Page", "Score", "Kept?"],
                datatype=["number", "str", "str", "str", "str"],
                interactive=False,
                wrap=True,
                label=None,
            )

        # ------------------------------------------------------------------
        # CONTEXT ACCORDION  (closed — verbose, expand when curious)
        # ------------------------------------------------------------------
        with gr.Accordion("Context Passed to Model", open=False):
            context_box = gr.Textbox(
                lines=15,
                max_lines=15,
                interactive=False,
                show_copy_button=True,
                show_label=False,
            )

        # ------------------------------------------------------------------
        # DIAGNOSTIC ACCORDION  (closed — educational deep-dive)
        # ------------------------------------------------------------------
        with gr.Accordion("Diagnostic & Educational Info", open=False):
            gr.Markdown("### Pipeline Timings")
            timings_df = gr.Dataframe(
                headers=["Step", "Time (ms)"],
                datatype=["str", "number"],
                interactive=False,
                label=None,
            )

            gr.Markdown("### Token Budget")
            token_budget_box = gr.Textbox(
                lines=5,
                max_lines=5,
                interactive=False,
                show_label=False,
            )

            gr.Markdown("### Active Model Configuration")
            model_config_box = gr.Textbox(
                lines=9,
                max_lines=9,
                interactive=False,
                show_label=False,
            )

            gr.Markdown("### Full Prompt Sent to LLM")
            full_prompt_box = gr.Textbox(
                lines=20,
                max_lines=20,
                interactive=False,
                show_copy_button=True,
                show_label=False,
            )

        # ------------------------------------------------------------------
        # WIRE UP COMPONENTS
        # ------------------------------------------------------------------
        outputs = [
            answer_box, chatbot, history_state, narration_box,
            sources_df, context_box, timings_df,
            token_budget_box, model_config_box, full_prompt_box,
        ]

        ask_btn.click(
            fn=query_fn,
            inputs=[question_box, history_state],
            outputs=outputs,
        )
        question_box.submit(
            fn=query_fn,
            inputs=[question_box, history_state],
            outputs=outputs,
        )
        clear_btn.click(
            fn=clear_fn,
            inputs=[],
            outputs=outputs,
        )

    return demo


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("   Local RAG Explorer — Gradio UI")
    print("=" * 60)

    try:
        init_db()
        print(f"  Loading models for: {ACTIVE_MODEL}")
        _models            = load_models(ACTIVE_MODEL)
        _model_config_text = _build_model_config_text(ACTIVE_MODEL)
        _ready             = True
        print(f"  {_models['vector_count']:,} vectors in ChromaDB")
        print("  Ready!\n")
    except Exception as exc:
        print(f"\nERROR during model loading: {exc}")
        print("Have you run 'python ingest.py' first?")
        sys.exit(1)

    demo = build_ui()
    demo.launch(server_name="127.0.0.1", server_port=7860)
