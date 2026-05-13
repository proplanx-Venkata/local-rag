# pipeline.py
#
# PURPOSE: Core RAG business logic — shared by the CLI (rag_query.py) and
# the Gradio UI (app.py).  Neither entry point duplicates this logic.
#
# Public interface:
#   build_prompt(model_key, context, question, history=None) -> str
#   load_models(model_key=None) -> dict
#   query_pipeline(question, retriever, llm, model_key, history) -> dict

import logging
import time

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from config import (
    AVAILABLE_MODELS, ACTIVE_MODEL, GPU_LAYERS_PER_MODEL,
    LLM_CONFIG, RETRIEVAL_CONFIG, RERANKER_CONFIG, OBSERVABILITY_CONFIG,
    CHROMA_DIR, EMBED_MODEL, HISTORY_TURNS, STOP_TOKENS,
)
from reranker import rerank, warm_up
from observability import log_trace

from typing import Generator

logger = logging.getLogger(__name__)


# =============================================================================
# PROMPT BUILDER
# =============================================================================

def build_prompt(
    model_key: str,
    context: str,
    question: str,
    history: list | None = None,
) -> str:
    """
    Assemble a ready-to-send prompt string formatted for the given model.

    Parameters:
        model_key — "gemma", "qwen", or "nemotron" (case-insensitive)
        context   — retrieved document chunks joined into one string
        question  — the user's current question
        history   — optional list of prior (question, answer) tuples
    """
    history = (history or [])[-HISTORY_TURNS:]

    # -------------------------------------------------------------------------
    # GEMMA FORMAT  <start_of_turn>user … <end_of_turn> <start_of_turn>model
    # -------------------------------------------------------------------------
    if "gemma" in model_key.lower():
        hist_block = ""
        for q, a in history:
            hist_block += (
                f"<start_of_turn>user\n{q}<end_of_turn>\n"
                f"<start_of_turn>model\n{a}<end_of_turn>\n"
            )
        return (
            hist_block
            + "<start_of_turn>user\n"
              "Use ONLY the context below to answer. "
              "If the answer is not in the context, say "
              "'I don't have that information in the provided documents.'\n\n"
              f"CONTEXT:\n{context}\n\n"
              f"QUESTION: {question}<end_of_turn>\n"
              "<start_of_turn>model\n"
        )

    # -------------------------------------------------------------------------
    # QWEN FORMAT  <|im_start|>system … <|im_end|> <|im_start|>user …
    # -------------------------------------------------------------------------
    elif "qwen" in model_key.lower():
        hist_block = ""
        for q, a in history:
            hist_block += (
                f"<|im_start|>user\n{q}<|im_end|>\n"
                f"<|im_start|>assistant\n{a}<|im_end|>\n"
            )
        return (
            "<|im_start|>system\n"
            "You are a helpful assistant. Answer using ONLY the provided context. "
            "If the answer is not in the context, say so clearly.<|im_end|>\n"
            + hist_block
            + "<|im_start|>user\n"
              f"CONTEXT:\n{context}\n\n"
              f"QUESTION: {question} /no_think<|im_end|>\n"
            # Pre-fill an empty <think> block so Qwen3 treats thinking as done.
            # /no_think is the soft switch; the empty block is the hard prefill —
            # both are needed for raw llama-cpp completion mode.
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    # -------------------------------------------------------------------------
    # NEMOTRON FORMAT  <extra_id_0>System … <extra_id_1>User …
    # -------------------------------------------------------------------------
    else:
        hist_block = ""
        for q, a in history:
            hist_block += f"<extra_id_1>User\n{q}\n<extra_id_1>Assistant\n{a}\n"
        return (
            "<extra_id_0>System\n"
            "Answer using ONLY the context provided. "
            "If the answer is not in the context, say "
            "'I don't have that information in the provided documents.'\n"
            + hist_block
            + "<extra_id_1>User\n"
              f"CONTEXT:\n{context}\n\n"
              f"QUESTION: {question}\n"
              "<extra_id_1>Assistant\n"
        )


# =============================================================================
# MODEL LOADER
# =============================================================================

def load_models(model_key: str = None) -> dict:
    """
    Load all heavy objects once and return them as a dict.

    Importing Llama is deferred to inside this function so that test modules
    importing pipeline.py do not trigger the 3 GB llama-cpp model load.

    Returns:
        {
            "embeddings":   HuggingFaceEmbeddings instance,
            "vectorstore":  Chroma instance,
            "retriever":    vectorstore.as_retriever(...),
            "llm":          Llama instance,
            "model_key":    str,
            "vector_count": int,
        }
    """
    from llama_cpp import Llama  # deferred import — keeps pytest fast

    model_key = model_key or ACTIVE_MODEL
    model_path = AVAILABLE_MODELS[model_key]

    if RERANKER_CONFIG["enabled"]:
        warm_up()

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
    )

    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": RETRIEVAL_CONFIG["top_k"]}
    )

    vector_count = vectorstore._collection.count()

    llm = Llama(
        model_path=model_path,
        n_ctx=LLM_CONFIG["n_ctx"],
        n_threads=LLM_CONFIG["n_threads"],
        n_gpu_layers=GPU_LAYERS_PER_MODEL[model_key],
        verbose=LLM_CONFIG["verbose"],
    )

    logger.info("Models loaded: %s (%d vectors in ChromaDB)", model_key, vector_count)
    return {
        "embeddings":   embeddings,
        "vectorstore":  vectorstore,
        "retriever":    retriever,
        "llm":          llm,
        "model_key":    model_key,
        "vector_count": vector_count,
    }


# =============================================================================
# QUERY PIPELINE
# =============================================================================

def query_pipeline(
    question:  str,
    retriever,           # from load_models()["retriever"]
    llm,                 # from load_models()["llm"]
    model_key: str,
    history:   list,     # list of (question, answer) tuples
) -> dict:
    """
    Run the full RAG pipeline for one question.

    Returns a structured dict consumed by both the CLI printer and the Gradio UI:
        {
            "answer":         str,
            "context":        str,        raw chunks joined by "\\n\\n---\\n\\n"
            "prompt":         str,        full formatted prompt sent to LLM
            "sources":        list,       [(Document, float|None), ...] top_n kept
            "all_scored":     list,       [(Document, float|None), ...] all top_k
            "timings_ms":     dict,       {"retrieval": ms, "rerank": ms, ...}
            "token_estimate": int,        len(prompt) // 4
        }
    """
    # ------------------------------------------------------------------
    # Step 1 — Retrieve candidates from ChromaDB
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    docs = retriever.invoke(question)
    retrieval_ms = (time.perf_counter() - t0) * 1000

    if not docs:
        logger.warning("No documents retrieved for question: %s", question[:80])
        return {
            "answer":         "No relevant documents found for that question.",
            "context":        "",
            "prompt":         "",
            "sources":        [],
            "all_scored":     [],
            "timings_ms":     {
                "retrieval": round(retrieval_ms, 1),
                "rerank":    0.0,
                "prompt":    0.0,
                "llm":       0.0,
            },
            "token_estimate": 0,
        }

    # ------------------------------------------------------------------
    # Step 2 — Rerank (or pass through with None scores)
    # ------------------------------------------------------------------
    t1 = time.perf_counter()
    if RERANKER_CONFIG["enabled"]:
        # Score ALL retrieved docs, then slice top_n for the LLM.
        # Calling with top_n=len(docs) returns every candidate scored & sorted.
        all_scored = rerank(question, docs, top_n=len(docs))
        sources    = all_scored[:RERANKER_CONFIG["top_n"]]
        kept_docs  = [doc for doc, _ in sources]
    else:
        # Reranker disabled: preserve vector-search order, use None as score.
        all_scored = [(doc, None) for doc in docs]
        sources    = all_scored[:RERANKER_CONFIG["top_n"]]
        kept_docs  = docs[:RERANKER_CONFIG["top_n"]]
    rerank_ms = (time.perf_counter() - t1) * 1000

    # ------------------------------------------------------------------
    # Step 3 — Build context string and LLM prompt
    # ------------------------------------------------------------------
    t2 = time.perf_counter()
    context = "\n\n---\n\n".join(d.page_content for d in kept_docs)
    prompt  = build_prompt(model_key, context, question, history=history)
    prompt_ms = (time.perf_counter() - t2) * 1000

    token_estimate = len(prompt) // 4

    # ------------------------------------------------------------------
    # Step 4 — Generate answer
    # ------------------------------------------------------------------
    stop = STOP_TOKENS.get(model_key, [])
    t3 = time.perf_counter()
    response = llm(
        prompt,
        max_tokens=LLM_CONFIG["max_tokens"],
        temperature=LLM_CONFIG["temperature"],
        stop=stop,
        echo=False,
    )
    llm_ms = (time.perf_counter() - t3) * 1000

    answer = response["choices"][0]["text"].strip()

    logger.debug(
        "Pipeline complete: %d docs → %d kept | tokens ~%d | llm %.0fms",
        len(docs), len(kept_docs), token_estimate, llm_ms,
    )

    total_ms = retrieval_ms + rerank_ms + prompt_ms + llm_ms
    log_trace(
        query=question,
        retrieved_chunks=all_scored,
        prompt=prompt,
        answer=answer,
        model=model_key,
        latency_ms=round(total_ms, 1),
    )

    return {
        "answer":         answer,
        "context":        context,
        "prompt":         prompt,
        "sources":        sources,
        "all_scored":     all_scored,
        "timings_ms":     {
            "retrieval": round(retrieval_ms, 1),
            "rerank":    round(rerank_ms, 1),
            "prompt":    round(prompt_ms, 1),
            "llm":       round(llm_ms, 1),
        },
        "token_estimate": token_estimate,
    }


# =============================================================================
# STREAMING QUERY PIPELINE  (used by the Gradio UI)
# =============================================================================

def query_pipeline_stream(
    question:  str,
    retriever,
    llm,
    model_key: str,
    history:   list,
) -> Generator[dict, None, None]:
    """
    Streaming generator variant of query_pipeline.

    Yields dicts with the same keys as query_pipeline, plus:
      "partial_answer": str  — accumulating token text during generation
      "done": bool           — True only on the final yield

    All fields except "answer", "timings_ms.llm", and "done" are populated
    from the very first yield (retrieval + reranking complete, LLM just starting).
    This lets the Gradio UI show sources and context immediately while the
    answer streams in token by token.
    """
    # ------------------------------------------------------------------
    # Steps 1-3: identical to query_pipeline
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    docs = retriever.invoke(question)
    retrieval_ms = (time.perf_counter() - t0) * 1000

    if not docs:
        yield {
            "answer": "No relevant documents found for that question.",
            "partial_answer": "No relevant documents found for that question.",
            "context": "", "prompt": "", "sources": [], "all_scored": [],
            "timings_ms": {
                "retrieval": round(retrieval_ms, 1),
                "rerank": 0.0, "prompt": 0.0, "llm": 0.0,
            },
            "token_estimate": 0,
            "done": True,
        }
        return

    t1 = time.perf_counter()
    if RERANKER_CONFIG["enabled"]:
        all_scored = rerank(question, docs, top_n=len(docs))
        sources    = all_scored[:RERANKER_CONFIG["top_n"]]
        kept_docs  = [doc for doc, _ in sources]
    else:
        all_scored = [(doc, None) for doc in docs]
        sources    = all_scored[:RERANKER_CONFIG["top_n"]]
        kept_docs  = docs[:RERANKER_CONFIG["top_n"]]
    rerank_ms = (time.perf_counter() - t1) * 1000

    t2 = time.perf_counter()
    context = "\n\n---\n\n".join(d.page_content for d in kept_docs)
    prompt  = build_prompt(model_key, context, question, history=history)
    prompt_ms = (time.perf_counter() - t2) * 1000
    token_estimate = len(prompt) // 4

    # Fields that are constant across all yields
    _base = {
        "context":        context,
        "prompt":         prompt,
        "sources":        sources,
        "all_scored":     all_scored,
        "token_estimate": token_estimate,
    }
    _pre_timings = {
        "retrieval": round(retrieval_ms, 1),
        "rerank":    round(rerank_ms, 1),
        "prompt":    round(prompt_ms, 1),
        "llm":       0.0,
    }

    # First yield: retrieval done, LLM not yet started → sources visible immediately
    yield {**_base, "answer": "", "partial_answer": "",
           "timings_ms": _pre_timings, "done": False}

    # ------------------------------------------------------------------
    # Step 4: stream tokens from the LLM
    # ------------------------------------------------------------------
    stop = STOP_TOKENS.get(model_key, [])
    t3 = time.perf_counter()
    accumulated = ""

    for chunk in llm(
        prompt,
        max_tokens=LLM_CONFIG["max_tokens"],
        temperature=LLM_CONFIG["temperature"],
        stop=stop,
        echo=False,
        stream=True,
    ):
        token = chunk["choices"][0]["text"]
        accumulated += token
        yield {**_base, "answer": accumulated, "partial_answer": accumulated,
               "timings_ms": _pre_timings, "done": False}

    llm_ms = (time.perf_counter() - t3) * 1000
    answer = accumulated.strip()

    logger.debug(
        "Stream complete: %d docs → %d kept | tokens ~%d | llm %.0fms",
        len(docs), len(kept_docs), token_estimate, llm_ms,
    )

    total_ms = retrieval_ms + rerank_ms + prompt_ms + llm_ms
    log_trace(
        query=question,
        retrieved_chunks=_base["all_scored"],
        prompt=_base["prompt"],
        answer=answer,
        model=model_key,
        latency_ms=round(total_ms, 1),
    )

    yield {**_base, "answer": answer, "partial_answer": answer,
           "timings_ms": {
               "retrieval": round(retrieval_ms, 1),
               "rerank":    round(rerank_ms, 1),
               "prompt":    round(prompt_ms, 1),
               "llm":       round(llm_ms, 1),
           },
           "done": True}
