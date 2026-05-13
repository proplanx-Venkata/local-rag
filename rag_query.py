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

from config import AVAILABLE_MODELS, ACTIVE_MODEL, RERANKER_CONFIG, LLM_CONFIG, EMBED_MODEL
from pipeline import load_models, query_pipeline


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
    args = parser.parse_args()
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
                src  = doc.metadata.get("source", "unknown")
                page = doc.metadata.get("page", "")
                key  = (src, page)
                if key in seen:
                    continue
                seen.add(key)
                page_str  = f" (page {int(page)+1})" if page != "" else ""
                score_str = f"  score: {score:.2f}" if score is not None else ""
                # Only show the kept sources in CLI (top_n)
                if display_num > RERANKER_CONFIG["top_n"]:
                    break
                print(f"  {display_num}. {src}{page_str}{score_str}")
                display_num += 1

        # Print answer
        print(f"\nAssistant: {result['answer']}")

        # Save to history for multi-turn context
        history.append((question, result["answer"]))

        print("-" * 60)


if __name__ == "__main__":
    main()
