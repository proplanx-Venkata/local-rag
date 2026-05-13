# tests/test_guardrails.py
"""
TDD tests for guardrails.py — written before implementation (Red phase).
Run: pytest tests/test_guardrails.py -v

All heavy deps (AnalyzerEngine, AnonymizerEngine, vectorstore) are mocked.
No NLP models are loaded during tests.
"""

import pytest
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_presidio(pii_entities=None, anonymized_text=None):
    """
    Return (mock_AnalyzerEngine_cls, mock_AnonymizerEngine_cls).

    pii_entities : list of mock RecognizerResult objects (default: empty = no PII)
    anonymized_text : text the anonymizer should return (default: original unchanged)
    """
    mock_ae_cls  = MagicMock()
    mock_ano_cls = MagicMock()

    mock_ae_cls.return_value.analyze.return_value = pii_entities or []

    if anonymized_text is not None:
        mock_anon_result = MagicMock()
        mock_anon_result.text = anonymized_text
        mock_ano_cls.return_value.anonymize.return_value = mock_anon_result

    return mock_ae_cls, mock_ano_cls


def _mock_vectorstore(relevance_score: float = 0.8):
    """Return a mock vectorstore whose top-1 relevance score is given."""
    mock_vs  = MagicMock()
    mock_doc = Document(page_content="relevant chunk", metadata={})
    mock_vs.similarity_search_with_relevance_scores.return_value = [(mock_doc, relevance_score)]
    return mock_vs


def _mock_embeddings():
    return MagicMock()


_ENABLED_CFG = {
    "enabled":              True,
    "pii_detection":        True,
    "topic_relevance":      True,
    "topic_threshold":      0.25,
    "confidence_threshold": 0.50,
}

_DISABLED_CFG = {**_ENABLED_CFG, "enabled": False}


# ---------------------------------------------------------------------------
# check_input — clean query
# ---------------------------------------------------------------------------

class TestCheckInputClean:

    def test_clean_query_is_allowed(self):
        from guardrails import check_input
        mock_ae, mock_ano = _mock_presidio()          # no PII
        mock_vs = _mock_vectorstore(relevance_score=0.8)        # on-topic

        with patch("guardrails.AnalyzerEngine",  mock_ae), \
             patch("guardrails.AnonymizerEngine", mock_ano), \
             patch("guardrails.GUARDRAILS_CONFIG", _ENABLED_CFG):
            result = check_input("What is RAG?", _mock_embeddings(), mock_vs)

        assert result.allowed is True
        assert result.reason == ""

    def test_clean_query_redacted_query_equals_original(self):
        from guardrails import check_input
        mock_ae, mock_ano = _mock_presidio()
        mock_vs = _mock_vectorstore(relevance_score=0.8)

        with patch("guardrails.AnalyzerEngine",  mock_ae), \
             patch("guardrails.AnonymizerEngine", mock_ano), \
             patch("guardrails.GUARDRAILS_CONFIG", _ENABLED_CFG):
            result = check_input("What is RAG?", _mock_embeddings(), mock_vs)

        assert result.redacted_query == "What is RAG?"


# ---------------------------------------------------------------------------
# check_input — PII detection
# ---------------------------------------------------------------------------

class TestCheckInputPII:

    def test_pii_query_is_redacted(self):
        """When PII is found, redacted_query must differ from the original."""
        from guardrails import check_input
        mock_entity = MagicMock()     # simulates a RecognizerResult
        mock_ae, mock_ano = _mock_presidio(
            pii_entities=[mock_entity],
            anonymized_text="My email is <EMAIL_ADDRESS>",
        )
        mock_vs = _mock_vectorstore(relevance_score=0.8)

        with patch("guardrails.AnalyzerEngine",  mock_ae), \
             patch("guardrails.AnonymizerEngine", mock_ano), \
             patch("guardrails.GUARDRAILS_CONFIG", _ENABLED_CFG):
            result = check_input(
                "My email is test@example.com", _mock_embeddings(), mock_vs
            )

        assert result.redacted_query == "My email is <EMAIL_ADDRESS>"

    def test_pii_redaction_does_not_block_query(self):
        """PII detection must redact but keep allowed=True."""
        from guardrails import check_input
        mock_entity = MagicMock()
        mock_ae, mock_ano = _mock_presidio(
            pii_entities=[mock_entity],
            anonymized_text="My SSN is <US_SSN>",
        )
        mock_vs = _mock_vectorstore(relevance_score=0.8)

        with patch("guardrails.AnalyzerEngine",  mock_ae), \
             patch("guardrails.AnonymizerEngine", mock_ano), \
             patch("guardrails.GUARDRAILS_CONFIG", _ENABLED_CFG):
            result = check_input(
                "My SSN is 123-45-6789", _mock_embeddings(), mock_vs
            )

        assert result.allowed is True

    def test_pii_detection_logs_warning(self):
        """A logger.warning must be emitted when PII is detected."""
        from guardrails import check_input
        mock_entity = MagicMock()
        mock_ae, mock_ano = _mock_presidio(
            pii_entities=[mock_entity],
            anonymized_text="redacted",
        )
        mock_vs = _mock_vectorstore(relevance_score=0.8)

        with patch("guardrails.AnalyzerEngine",  mock_ae), \
             patch("guardrails.AnonymizerEngine", mock_ano), \
             patch("guardrails.GUARDRAILS_CONFIG", _ENABLED_CFG), \
             patch("guardrails.logger") as mock_logger:
            check_input("email test@example.com", _mock_embeddings(), mock_vs)

        mock_logger.warning.assert_called_once()


# ---------------------------------------------------------------------------
# check_input — topic relevance
# ---------------------------------------------------------------------------

class TestCheckInputTopicRelevance:

    def test_off_topic_query_is_blocked(self):
        """Score below threshold → allowed=False, reason='off-topic'."""
        from guardrails import check_input
        mock_ae, mock_ano = _mock_presidio()
        mock_vs = _mock_vectorstore(relevance_score=0.10)   # below 0.25 threshold

        with patch("guardrails.AnalyzerEngine",  mock_ae), \
             patch("guardrails.AnonymizerEngine", mock_ano), \
             patch("guardrails.GUARDRAILS_CONFIG", _ENABLED_CFG):
            result = check_input(
                "What is the weather in Dallas?", _mock_embeddings(), mock_vs
            )

        assert result.allowed is False
        assert result.reason == "off-topic"

    def test_on_topic_query_is_allowed(self):
        """Score above threshold → allowed=True."""
        from guardrails import check_input
        mock_ae, mock_ano = _mock_presidio()
        mock_vs = _mock_vectorstore(relevance_score=0.75)   # above 0.25

        with patch("guardrails.AnalyzerEngine",  mock_ae), \
             patch("guardrails.AnonymizerEngine", mock_ano), \
             patch("guardrails.GUARDRAILS_CONFIG", _ENABLED_CFG):
            result = check_input(
                "What is my work experience?", _mock_embeddings(), mock_vs
            )

        assert result.allowed is True

    def test_score_exactly_at_threshold_is_allowed(self):
        """Score == threshold is NOT below threshold — must pass through."""
        from guardrails import check_input
        mock_ae, mock_ano = _mock_presidio()
        mock_vs = _mock_vectorstore(relevance_score=0.25)   # exactly at threshold

        with patch("guardrails.AnalyzerEngine",  mock_ae), \
             patch("guardrails.AnonymizerEngine", mock_ano), \
             patch("guardrails.GUARDRAILS_CONFIG", _ENABLED_CFG):
            result = check_input("a question", _mock_embeddings(), mock_vs)

        assert result.allowed is True


# ---------------------------------------------------------------------------
# check_output — confidence threshold
# ---------------------------------------------------------------------------

class TestCheckOutput:

    def test_low_confidence_output_flags_warning(self):
        """top_score below confidence_threshold → reason='low-confidence', allowed=True."""
        from guardrails import check_output

        with patch("guardrails.GUARDRAILS_CONFIG", _ENABLED_CFG):
            result = check_output(answer="some answer", top_score=0.30)

        assert result.allowed is True
        assert result.reason == "low-confidence"

    def test_high_confidence_output_is_clean(self):
        """top_score above threshold → reason=''."""
        from guardrails import check_output

        with patch("guardrails.GUARDRAILS_CONFIG", _ENABLED_CFG):
            result = check_output(answer="some answer", top_score=0.80)

        assert result.allowed is True
        assert result.reason == ""

    def test_none_score_does_not_flag_confidence(self):
        """When reranker is off (score=None), confidence check must be skipped."""
        from guardrails import check_output

        with patch("guardrails.GUARDRAILS_CONFIG", _ENABLED_CFG):
            result = check_output(answer="some answer", top_score=None)

        assert result.reason != "low-confidence"

    def test_score_exactly_at_threshold_is_clean(self):
        """Score == confidence_threshold is NOT below it — no warning."""
        from guardrails import check_output

        with patch("guardrails.GUARDRAILS_CONFIG", _ENABLED_CFG):
            result = check_output(answer="answer", top_score=0.50)

        assert result.reason == ""


# ---------------------------------------------------------------------------
# Disabled flag
# ---------------------------------------------------------------------------

class TestGuardrailsDisabled:

    def test_disabled_flag_skips_all_checks(self):
        """When enabled=False, check_input must always return allowed=True."""
        from guardrails import check_input
        mock_ae, mock_ano = _mock_presidio()
        mock_vs = _mock_vectorstore(relevance_score=0.01)  # would block if enabled

        with patch("guardrails.AnalyzerEngine",  mock_ae), \
             patch("guardrails.AnonymizerEngine", mock_ano), \
             patch("guardrails.GUARDRAILS_CONFIG", _DISABLED_CFG):
            result = check_input("off topic question", _mock_embeddings(), mock_vs)

        assert result.allowed is True
        assert result.reason == ""

    def test_disabled_flag_skips_output_check(self):
        """When enabled=False, check_output must always return allowed=True, reason=''."""
        from guardrails import check_output

        with patch("guardrails.GUARDRAILS_CONFIG", _DISABLED_CFG):
            result = check_output(answer="answer", top_score=0.01)

        assert result.allowed is True
        assert result.reason == ""

    def test_disabled_flag_does_not_call_presidio(self):
        """When enabled=False, AnalyzerEngine must never be instantiated."""
        from guardrails import check_input
        mock_ae, mock_ano = _mock_presidio()
        mock_vs = _mock_vectorstore()

        with patch("guardrails.AnalyzerEngine",  mock_ae), \
             patch("guardrails.AnonymizerEngine", mock_ano), \
             patch("guardrails.GUARDRAILS_CONFIG", _DISABLED_CFG):
            check_input("a question", _mock_embeddings(), mock_vs)

        mock_ae.assert_not_called()


# ---------------------------------------------------------------------------
# scrub_documents — ingest-time PII redaction
# ---------------------------------------------------------------------------

_SCRUB_ENABLED_CFG  = {**_ENABLED_CFG, "scrub_pii_at_ingest": True}
_SCRUB_DISABLED_CFG = {**_ENABLED_CFG, "scrub_pii_at_ingest": False}


class TestScrubDocuments:

    def test_clean_doc_is_returned_unchanged(self):
        """Document with no PII must come back with identical page_content."""
        from guardrails import scrub_documents
        mock_ae, mock_ano = _mock_presidio(pii_entities=[])   # no PII detected

        with patch("guardrails.AnalyzerEngine",  mock_ae), \
             patch("guardrails.AnonymizerEngine", mock_ano), \
             patch("guardrails.GUARDRAILS_CONFIG", _SCRUB_ENABLED_CFG):
            docs = [Document(page_content="This is a clean document.", metadata={})]
            result = scrub_documents(docs)

        assert result[0].page_content == "This is a clean document."

    def test_pii_in_doc_is_redacted(self):
        """page_content containing PII must be replaced by the anonymised text."""
        from guardrails import scrub_documents
        mock_entity = MagicMock()
        mock_ae, mock_ano = _mock_presidio(
            pii_entities=[mock_entity],
            anonymized_text="SSN is <US_SSN>",
        )

        with patch("guardrails.AnalyzerEngine",  mock_ae), \
             patch("guardrails.AnonymizerEngine", mock_ano), \
             patch("guardrails.GUARDRAILS_CONFIG", _SCRUB_ENABLED_CFG):
            docs = [Document(page_content="SSN is 123-45-6789", metadata={"source": "test.pdf"})]
            result = scrub_documents(docs)

        assert result[0].page_content == "SSN is <US_SSN>"

    def test_metadata_preserved_after_redaction(self):
        """Metadata must be unchanged even when page_content is redacted."""
        from guardrails import scrub_documents
        mock_entity = MagicMock()
        mock_ae, mock_ano = _mock_presidio(
            pii_entities=[mock_entity],
            anonymized_text="redacted",
        )
        original_meta = {"source": "report.pdf", "page": 3}

        with patch("guardrails.AnalyzerEngine",  mock_ae), \
             patch("guardrails.AnonymizerEngine", mock_ano), \
             patch("guardrails.GUARDRAILS_CONFIG", _SCRUB_ENABLED_CFG):
            docs = [Document(page_content="SSN: 123-45-6789", metadata=original_meta)]
            result = scrub_documents(docs)

        assert result[0].metadata == original_meta

    def test_disabled_flag_returns_docs_unmodified(self):
        """When scrub_pii_at_ingest=False, presidio must not be called."""
        from guardrails import scrub_documents
        mock_ae, mock_ano = _mock_presidio()

        with patch("guardrails.AnalyzerEngine",  mock_ae), \
             patch("guardrails.AnonymizerEngine", mock_ano), \
             patch("guardrails.GUARDRAILS_CONFIG", _SCRUB_DISABLED_CFG):
            docs = [Document(page_content="SSN is 123-45-6789", metadata={})]
            result = scrub_documents(docs)

        assert result[0].page_content == "SSN is 123-45-6789"
        mock_ae.assert_not_called()

    def test_multiple_docs_all_scrubbed(self):
        """Every document in the list must be processed."""
        from guardrails import scrub_documents
        mock_entity = MagicMock()
        mock_ae, mock_ano = _mock_presidio(
            pii_entities=[mock_entity],
            anonymized_text="<REDACTED>",
        )

        with patch("guardrails.AnalyzerEngine",  mock_ae), \
             patch("guardrails.AnonymizerEngine", mock_ano), \
             patch("guardrails.GUARDRAILS_CONFIG", _SCRUB_ENABLED_CFG):
            docs = [
                Document(page_content="email: a@b.com", metadata={}),
                Document(page_content="phone: 555-1234", metadata={}),
            ]
            result = scrub_documents(docs)

        assert len(result) == 2
        assert all(d.page_content == "<REDACTED>" for d in result)
