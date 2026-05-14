# rag_query.py
#
# PURPOSE: CLI entry point for the Local RAG system.
# All pipeline logic lives in pipeline.py — this file only handles
# argument parsing, startup display, and printing results to the terminal.
#
# USAGE:
#   python rag_query.py                    # uses ACTIVE_MODEL from config.py
#   python rag_query.py --model qwen
#   python rag_query.py --model nemotron
#   python rag_query.py --model gemma

import argparse
import sys

# Windows redirects (> file) default to cp1252 which can't encode many Unicode chars
# found in real documents. Force UTF-8 so --traces --full always writes cleanly.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from config import AVAILABLE_MODELS, ACTIVE_MODEL, RERANKER_CONFIG, LLM_CONFIG, EMBED_MODEL, OBSERVABILITY_CONFIG, GUARDRAILS_CONFIG
from pipeline import load_models, query_pipeline
from observability import init_db, get_traces, get_trace_by_id
from guardrails import check_input, check_output


def _print_traces(limit: int, full: bool = False) -> None:
    """Print the most recent N traces. Summary table by default; full blocks with full=True."""
    init_db()
    traces = get_traces(limit=limit)
    if not traces:
        print("No traces logged yet. Ask a question first.")
        return

    if full:
        for t in traces:
            _print_trace_block(t)
        return

    print(f"\nRecent traces (last {len(traces)}):")
    print("-" * 90)
    print(f"{'ID':>4}  {'Timestamp':19}  {'Model':8}  {'Score':>6}  {'Latency':>9}  Answer")
    print("-" * 90)
    for t in traces:
        score_str   = f"{t['top_score']:.2f}" if t["top_score"] is not None else " N/A"
        latency_str = f"{t['latency_ms']:.0f}ms"
        answer_snip = (t["answer"] or "")[:45].replace("\n", " ")
        if len(t["answer"] or "") > 45:
            answer_snip += "..."
        print(f"{t['id']:>4}  {t['timestamp']:19}  {t['model']:8}  {score_str:>6}  {latency_str:>9}  {answer_snip}")
    print("-" * 90)
    print("  Tip: --full to see complete content  |  --trace-id N to drill into one trace")


def _print_trace_block(t: dict) -> None:
    """Print all fields of a single trace with no truncation."""
    score_str   = f"{t['top_score']:.2f}" if t["top_score"] is not None else "N/A"
    latency_str = f"{t['latency_ms']:.0f}ms" if t["latency_ms"] is not None else "N/A"
    print("\n" + "=" * 80)
    print(f"  Trace #{t['id']}  |  {t['timestamp']}  |  model: {t['model']}  |  latency: {latency_str}  |  score: {score_str}  |  chunks: {t['num_chunks']}")
    print("=" * 80)
    print(f"\n-- QUERY --\n{t['query']}")
    print(f"\n-- ANSWER --\n{t['answer']}")
    if t.get("top_chunk"):
        print(f"\n-- TOP CHUNK --\n{t['top_chunk']}")
    if t.get("prompt"):
        print(f"\n-- PROMPT --\n{t['prompt']}")
    else:
        print("\n-- PROMPT -- (not stored -- log_prompt=False in config)")
    print("=" * 80)


def _print_trace_by_id(trace_id: int) -> None:
    """Print a single trace in full detail by its id."""
    init_db()
    t = get_trace_by_id(trace_id)
    if t is None:
        print(f"No trace found with id={trace_id}.")
        return
    _print_trace_block(t)


def main() -> None:

    # -------------------------------------------------------------------------
    # PARSE COMMAND-LINE ARGUMENTS
    # -------------------------------------------------------------------------
    parser = argparse.ArgumentParser(description="Local RAG — CLI")
    parser.add_argument(
        "--model",
        choices=list(AVAILABLE_MODELS.keys()),
        default=None,
        help="Model to use: gemma | nemotron | qwen  (default: from config.py)",
    )
    parser.add_argument(
        "--traces",
        action="store_true",
        help="Print recent query traces from obs_traces.db and exit.",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=10,
        help="Number of traces to show with --traces (default: 10).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="With --traces: print every field in full with no truncation.",
    )
    parser.add_argument(
        "--trace-id",
        type=int,
        metavar="N",
        help="Print the complete content of a single trace by its id, then exit.",
    )
    args = parser.parse_args()

    if args.trace_id is not None:
        _print_trace_by_id(args.trace_id)
        return

    if args.traces:
        _print_traces(args.n, full=args.full)
        return

    model_key = args.model or ACTIVE_MODEL

    # -------------------------------------------------------------------------
    # STARTUP BANNER
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("   Local RAG System — llama.cpp / ChromaDB")
    print("=" * 60)
    print(f"  Model   : {model_key}")
    print(f"  Path    : {AVAILABLE_MODELS[model_key]}")
    print(f"  Embed   : {EMBED_MODEL}")
    print(f"  Context : {LLM_CONFIG['n_ctx']} tokens")
    print(f"  Threads : {LLM_CONFIG['n_threads']}")
    print("=" * 60 + "\n")

    # -------------------------------------------------------------------------
    # LOAD ALL MODELS (once — stays in RAM for the whole session)
    # -------------------------------------------------------------------------
    if RERANKER_CONFIG["enabled"]:
        print("Loading reranker ...")

    print("Loading embedding model ...")
    print("Loading vector store ...")

    init_db()   # create obs_traces.db table if it doesn't exist yet

    try:
        models = load_models(model_key)
    except Exception as e:
        print(f"\nERROR loading models: {e}")
        sys.exit(1)

    print(f"  {models['vector_count']} vectors loaded from ChromaDB")
    print(f"\nLoading LLM (may take 20–60s on first load) ...")
    print("  LLM ready!\n")
    print("Type your question and press Enter.")
    print("Commands: 'sources' to toggle source display | 'quit' to exit")
    print("-" * 60)

    # -------------------------------------------------------------------------
    # INTERACTIVE QUESTION-ANSWER LOOP
    # -------------------------------------------------------------------------
    show_sources = True
    history: list = []

    while True:
        try:
            question = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not question:
            continue

        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if question.lower() == "sources":
            show_sources = not show_sources
            print(f"  Source display: {'ON' if show_sources else 'OFF'}")
            continue

        # ------------------------------------------------------------------
        # Input guardrail — runs before retrieval
        # ------------------------------------------------------------------
        guard_in = check_input(question, models["embeddings"], models["vectorstore"])
        if not guard_in.allowed:
            print(f"\n[Guardrail] Blocked: {guard_in.reason}")
            print("-" * 60)
            continue   # skip pipeline + logging for blocked queries
        if guard_in.redacted_query != question:
            print("[Guardrail] PII detected and redacted from query")
            question = guard_in.redacted_query

        # Run the shared pipeline
        result = query_pipeline(
            question,
            models["retriever"],
            models["llm"],
            model_key,
            history,
        )

        # Display sources
        if show_sources:
            label = "Sources — reranked" if RERANKER_CONFIG["enabled"] else "Retrieved sources"
            print(f"\n[{label}]")
            seen: set = set()
            display_num = 1
            for doc, score in result["all_scored"]:
                src       = doc.metadata.get("source", "unknown")
                page      = doc.metadata.get("page", "")
                breadcrumb = doc.metadata.get("path_context", "")
                filename  = src.replace("\\", "/").split("/")[-1]
                key       = (src, page)
                if key in seen:
                    continue
                seen.add(key)
                label     = f"{breadcrumb} › {filename}" if breadcrumb else filename
                page_str  = f" (page {int(page)+1})" if page != "" else ""
                score_str = f"  score: {score:.2f}" if score is not None else ""
                if display_num > RERANKER_CONFIG["top_n"]:
                    break
                print(f"  {display_num}. {label}{page_str}{score_str}")
                display_num += 1

        # Print answer
        print(f"\nAssistant: {result['answer']}")

        # ------------------------------------------------------------------
        # Output guardrail — confidence check after generation
        # ------------------------------------------------------------------
        top_score = result["all_scored"][0][1] if result["all_scored"] else None
        guard_out = check_output(result["answer"], top_score)
        if guard_out.reason == "low-confidence":
            print("⚠  Low confidence — answer may not be grounded in your documents.")

        # Save to history for multi-turn context
        history.append((question, result["answer"]))

        if OBSERVABILITY_CONFIG["enabled"]:
            total_ms = sum(result["timings_ms"].values())
            print(f"[logged · {total_ms:.0f}ms]")

        print("-" * 60)


if __name__ == "__main__":
    main()
