# guardrails.py
#
# PURPOSE: Three lightweight safety layers applied to every RAG query.
# None of these layers require loading an extra LLM — they reuse components
# already in memory (embeddings, vectorstore) or use small CPU-fast models.
#
# Public interface:
#   check_input(query, embeddings, vectorstore) -> GuardrailResult
#   check_output(answer, top_score)             -> GuardrailResult
#
# Layer 1 — PII detection  (input):  redact emails, SSNs, phones, etc.
# Layer 2 — Topic relevance (input):  block queries unrelated to indexed docs
# Layer 3 — Confidence check (output): warn when reranker score is low

import logging
from dataclasses import dataclass

from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
from langchain_core.documents import Document

from config import GUARDRAILS_CONFIG

logger = logging.getLogger(__name__)


@dataclass
class GuardrailResult:
    allowed:        bool   # False = block the query entirely
    reason:         str    # "" if clean; "off-topic" or "low-confidence" if flagged
    redacted_query: str    # query with PII replaced by type tags, or original if clean


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _redact_pii(text: str) -> str:
    """
    Run presidio PII detection + anonymisation on text.

    Creates fresh engine instances each call (no caching) so that the module
    is fully mockable in tests without shared state between test cases.
    Explicitly configured to use en_core_web_sm (not en_core_web_lg) for
    CPU efficiency on resource-constrained hardware.
    """
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    provider = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
    })
    analyzer  = AnalyzerEngine(nlp_engine=provider.create_engine())
    anonymizer = AnonymizerEngine()

    entities = analyzer.analyze(text=text, language="en")
    if not entities:
        return text

    return anonymizer.anonymize(text=text, analyzer_results=entities).text


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def scrub_documents(docs: list) -> list:
    """
    Redact PII from every document's page_content at ingest time.

    Called by ingest.py after loading docs but before chunking, so PII never
    enters the vector store or the embedding index.

    Returns a new list — original Document objects are not mutated.
    No-ops (returns docs unchanged) when scrub_pii_at_ingest is False.
    """
    if not GUARDRAILS_CONFIG.get("scrub_pii_at_ingest", False):
        return docs

    scrubbed = []
    for doc in docs:
        redacted = _redact_pii(doc.page_content)
        if redacted != doc.page_content:
            logger.warning(
                "PII redacted from document: %s",
                doc.metadata.get("source", "unknown"),
            )
            doc = Document(page_content=redacted, metadata=doc.metadata)
        scrubbed.append(doc)
    return scrubbed


def check_input(
    query:       str,
    embeddings,       # loaded HuggingFaceEmbeddings — already in RAM, no extra cost
    vectorstore,      # loaded Chroma instance — already in RAM, no extra cost
) -> GuardrailResult:
    """
    Run all input-side guardrail layers before the query reaches the retriever.

    Returns a GuardrailResult with:
      allowed=False   if the query should be blocked entirely (off-topic)
      allowed=True    otherwise, with redacted_query carrying any PII-scrubbed text
    """
    if not GUARDRAILS_CONFIG["enabled"]:
        return GuardrailResult(allowed=True, reason="", redacted_query=query)

    redacted = query

    # ------------------------------------------------------------------
    # Layer 1 — PII detection
    # Redacts but does NOT block — the anonymised query proceeds.
    # ------------------------------------------------------------------
    if GUARDRAILS_CONFIG["pii_detection"]:
        redacted = _redact_pii(query)
        if redacted != query:
            logger.warning("PII detected and redacted from query")

    # ------------------------------------------------------------------
    # Layer 2 — Topic relevance
    # Uses the already-loaded vectorstore (zero extra RAM).
    # similarity_search_with_relevance_scores returns (doc, score) pairs
    # where score ∈ [0, 1]: 1 = identical meaning, 0 = unrelated.
    # ------------------------------------------------------------------
    if GUARDRAILS_CONFIG["topic_relevance"]:
        hits = vectorstore.similarity_search_with_relevance_scores(redacted, k=1)
        if hits:
            _, score = hits[0]
            if score < GUARDRAILS_CONFIG["topic_threshold"]:
                return GuardrailResult(
                    allowed=False, reason="off-topic", redacted_query=redacted
                )

    return GuardrailResult(allowed=True, reason="", redacted_query=redacted)


def check_output(
    answer:    str,
    top_score: float | None,   # reranker score of best chunk; None when reranker off
) -> GuardrailResult:
    """
    Run the output-side confidence guardrail after the LLM generates an answer.

    Never blocks (allowed is always True) — low confidence is a warning, not a veto.
    """
    if not GUARDRAILS_CONFIG["enabled"]:
        return GuardrailResult(allowed=True, reason="", redacted_query="")

    # Layer 3 — Confidence threshold
    # Skip when reranker is off (top_score=None) — no score to compare.
    if top_score is not None and top_score < GUARDRAILS_CONFIG["confidence_threshold"]:
        return GuardrailResult(allowed=True, reason="low-confidence", redacted_query="")

    return GuardrailResult(allowed=True, reason="", redacted_query="")
