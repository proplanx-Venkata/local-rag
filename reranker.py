# reranker.py
#
# PURPOSE: Cross-encoder reranking — Phase 2 of the local RAG pipeline.
#
# Vector similarity (Phase 1) scores query vs chunk independently.
# A cross-encoder reads query + chunk TOGETHER in one pass, producing a
# more accurate relevance score at the cost of speed.  The pattern:
#   cast wide net  → vector search, top_k=10 (fast, approximate)
#   trim to best   → reranker, top_n=3   (slower, accurate)
#
# The result: speed of vector search, accuracy of cross-encoder scoring.

import logging
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document
from config import RERANKER_CONFIG

logger = logging.getLogger(__name__)

# Module-level cache so the CrossEncoder is loaded once per model name per session.
# Loading is ~1–2 s and 90 MB — doing it per query would stall every answer.
_encoder_cache: dict[str, CrossEncoder] = {}


def _get_encoder(model_name: str) -> CrossEncoder:
    if model_name not in _encoder_cache:
        logger.debug("Loading CrossEncoder: %s", model_name)
        _encoder_cache[model_name] = CrossEncoder(model_name)
    return _encoder_cache[model_name]


def warm_up(model_name: str = None) -> None:
    """Pre-load the cross-encoder at startup so the first query doesn't stall."""
    _get_encoder(model_name or RERANKER_CONFIG["model"])


def rerank(
    query: str,
    docs: list,
    top_n: int = 3,
    model_name: str = None,
) -> list[tuple]:
    """
    Score each (query, chunk) pair with a cross-encoder and return the top_n.

    Parameters:
        query      — the user's question
        docs       — list of LangChain Document objects from the retriever
        top_n      — how many chunks to keep after scoring
        model_name — cross-encoder model name; defaults to RERANKER_CONFIG["model"]

    Returns:
        List of (Document, float) tuples sorted by score descending, length ≤ top_n.
        Returns [] immediately if docs is empty.
    """
    if not docs:
        return []

    model_name = model_name or RERANKER_CONFIG["model"]
    ce = _get_encoder(model_name)

    # Feed every (query, chunk) pair to the cross-encoder simultaneously.
    # predict() returns a numpy array of relevance scores, one per pair.
    pairs = [(query, doc.page_content) for doc in docs]
    raw_scores = ce.predict(pairs)

    # Sort by score descending and take the top_n.
    ranked = sorted(
        zip(docs, raw_scores),
        key=lambda x: x[1],
        reverse=True,
    )[:top_n]

    # Normalise scores to Python float (predict() may return numpy float32).
    result = [(doc, float(score)) for doc, score in ranked]

    if result:
        logger.debug(
            "Reranker: top=%.3f  bottom=%.3f  kept=%d/%d",
            result[0][1], result[-1][1], len(result), len(docs),
        )

    return result
