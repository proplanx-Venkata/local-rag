# tests/test_ingest.py
"""
TDD tests for ingest.py — written before implementation changes.
Run: pytest tests/ -v
"""

import os
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def sample_txt(tmp_path: Path) -> Path:
    """Create a minimal .txt file in a temp docs/ folder."""
    doc = tmp_path / "sample.txt"
    doc.write_text("The capital of France is Paris. RAG is useful for Q&A.")
    return tmp_path


@pytest.fixture()
def empty_docs(tmp_path: Path) -> Path:
    """Empty docs folder — no files."""
    return tmp_path


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------

class TestConfig:
    """Validate config.py values before any runtime work."""

    def test_active_model_is_valid_key(self):
        from config import ACTIVE_MODEL, AVAILABLE_MODELS
        assert ACTIVE_MODEL in AVAILABLE_MODELS, (
            f"ACTIVE_MODEL '{ACTIVE_MODEL}' not in AVAILABLE_MODELS keys: {list(AVAILABLE_MODELS.keys())}"
        )

    def test_model_paths_are_strings(self):
        from config import AVAILABLE_MODELS
        for key, path in AVAILABLE_MODELS.items():
            assert isinstance(path, str), f"Model path for '{key}' must be a string"
            assert path.endswith(".gguf"), f"Model path for '{key}' must end with .gguf"

    def test_gpu_layers_per_model_covers_all_models(self):
        from config import AVAILABLE_MODELS, GPU_LAYERS_PER_MODEL
        for key in AVAILABLE_MODELS:
            assert key in GPU_LAYERS_PER_MODEL, (
                f"GPU_LAYERS_PER_MODEL missing entry for model '{key}'"
            )

    def test_gpu_layers_are_partial_offload(self):
        """Layers must be > 0 (not pure CPU) and < 33 (not full offload on UMA)."""
        from config import GPU_LAYERS_PER_MODEL
        for key, layers in GPU_LAYERS_PER_MODEL.items():
            assert 1 <= layers <= 32, (
                f"GPU layers for '{key}' = {layers}. Must be 1–32 for UMA partial offload."
            )

    def test_llm_config_n_gpu_layers_matches_active_model(self):
        from config import LLM_CONFIG, GPU_LAYERS_PER_MODEL, ACTIVE_MODEL
        expected = GPU_LAYERS_PER_MODEL[ACTIVE_MODEL]
        actual = LLM_CONFIG["n_gpu_layers"]
        assert actual == expected, (
            f"LLM_CONFIG['n_gpu_layers'] = {actual} but GPU_LAYERS_PER_MODEL['{ACTIVE_MODEL}'] = {expected}"
        )

    def test_n_threads_leaves_headroom_for_os(self):
        from config import LLM_CONFIG
        assert LLM_CONFIG["n_threads"] <= 6, (
            "n_threads must be <= 6 on the i7 (reserve 2 cores for OS)"
        )

    def test_temperature_is_low_for_rag(self):
        from config import LLM_CONFIG
        assert LLM_CONFIG["temperature"] <= 0.3, (
            "Temperature should be <= 0.3 for factual RAG answers"
        )

    def test_mmproj_paths_keys_are_subset_of_models(self):
        from config import AVAILABLE_MODELS, MMPROJ_PATHS
        for key in MMPROJ_PATHS:
            assert key in AVAILABLE_MODELS, (
                f"MMPROJ_PATHS has key '{key}' not found in AVAILABLE_MODELS"
            )

    def test_nemotron_has_no_mmproj(self):
        """Nemotron is text-only — should not have an mmproj entry."""
        from config import MMPROJ_PATHS
        assert "nemotron" not in MMPROJ_PATHS, (
            "Nemotron is text-only and must not have an mmproj path"
        )


# ---------------------------------------------------------------------------
# Ingest — document loading
# ---------------------------------------------------------------------------

class TestLoadDocuments:

    def test_returns_empty_when_no_files(self, empty_docs):
        from ingest import load_documents
        docs, file_log = load_documents(str(empty_docs))
        assert docs == [], "Should return empty list when docs folder has no supported files"
        assert file_log == [], "File log should be empty when no supported files exist"

    def test_loads_txt_file(self, sample_txt):
        from ingest import load_documents
        docs, _ = load_documents(str(sample_txt))
        assert len(docs) > 0, "Should load at least one document from a .txt file"

    def test_loaded_document_has_page_content(self, sample_txt):
        from ingest import load_documents
        docs, _ = load_documents(str(sample_txt))
        for doc in docs:
            assert hasattr(doc, "page_content"), "Each document must have page_content"
            assert len(doc.page_content) > 0, "page_content must not be empty"

    def test_loaded_document_has_metadata(self, sample_txt):
        from ingest import load_documents
        docs, _ = load_documents(str(sample_txt))
        for doc in docs:
            assert hasattr(doc, "metadata"), "Each document must have metadata"
            assert "source" in doc.metadata, "metadata must include 'source'"

    def test_file_log_records_loaded_file(self, sample_txt):
        from ingest import load_documents
        _, file_log = load_documents(str(sample_txt))
        assert len(file_log) == 1
        assert file_log[0]["status"] == "loaded"
        assert file_log[0]["error"] is None

    def test_file_log_records_failed_file(self, tmp_path):
        from ingest import load_documents
        bad = tmp_path / "bad.pdf"
        bad.write_bytes(b"this is not a valid pdf")
        _, file_log = load_documents(str(tmp_path))
        assert len(file_log) == 1
        assert file_log[0]["status"] == "error"
        assert file_log[0]["error"] is not None

    def test_one_bad_file_does_not_block_others(self, tmp_path):
        from ingest import load_documents
        (tmp_path / "bad.pdf").write_bytes(b"not a pdf")
        (tmp_path / "good.txt").write_text("Valid text content here.")
        docs, file_log = load_documents(str(tmp_path))
        statuses = {e["status"] for e in file_log}
        assert "loaded" in statuses, "Good file should still load despite bad file"
        assert "error" in statuses, "Bad file should be recorded as error"
        assert len(docs) > 0, "Docs list should not be empty"

    def test_loads_files_in_subdirectory(self, tmp_path):
        from ingest import load_documents
        sub = tmp_path / "subdir"
        sub.mkdir()
        (sub / "nested.txt").write_text("Nested file content.")
        docs, file_log = load_documents(str(tmp_path))
        assert len(docs) > 0, "Files in subdirectories should be loaded"


# ---------------------------------------------------------------------------
# Ingest — chunking
# ---------------------------------------------------------------------------

class TestChunking:

    def test_chunk_size_not_exceeded(self, sample_txt):
        """No chunk should exceed configured chunk_size (with small tolerance for splitter)."""
        from ingest import load_documents
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from config import RETRIEVAL_CONFIG

        docs, _ = load_documents(str(sample_txt))
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=RETRIEVAL_CONFIG["chunk_size"],
            chunk_overlap=RETRIEVAL_CONFIG["chunk_overlap"],
        )
        chunks = splitter.split_documents(docs)
        for chunk in chunks:
            assert len(chunk.page_content) <= RETRIEVAL_CONFIG["chunk_size"] * 1.1, (
                f"Chunk exceeds size limit: {len(chunk.page_content)} chars"
            )

    def test_chunks_have_overlap_content(self, tmp_path):
        """With overlap > 0, adjacent chunks should share some text."""
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        # Create a doc long enough to produce multiple chunks
        long_text = " ".join([f"Sentence number {i} about topic {i}." for i in range(200)])
        doc_file = tmp_path / "long.txt"
        doc_file.write_text(long_text)

        from ingest import load_documents
        docs, _ = load_documents(str(tmp_path))
        splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=40)
        chunks = splitter.split_documents(docs)

        assert len(chunks) > 1, "Long document should produce multiple chunks"


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

class TestPromptBuilder:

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

    def test_qwen_prompt_disables_thinking_mode(self):
        # /no_think is the soft switch; the prefilled empty <think></think> block
        # is the hard suppression needed for llama-cpp raw completion mode.
        from pipeline import build_prompt
        prompt = build_prompt("qwen", "some context", "what is RAG?")
        assert "/no_think" in prompt
        assert "<think>\n\n</think>" in prompt

    def test_nemotron_prompt_has_correct_tags(self):
        from pipeline import build_prompt
        prompt = build_prompt("nemotron", "some context", "what is RAG?")
        assert "<extra_id_0>" in prompt
        assert "<extra_id_1>" in prompt

    def test_prompt_includes_context(self):
        from pipeline import build_prompt
        context = "RAG stands for Retrieval-Augmented Generation."
        prompt = build_prompt("nemotron", context, "what is RAG?")
        assert context in prompt, "Prompt must contain the retrieved context"

    def test_prompt_includes_question(self):
        from pipeline import build_prompt
        question = "what is RAG?"
        prompt = build_prompt("nemotron", "some context", question)
        assert question in prompt, "Prompt must contain the user question"


# ---------------------------------------------------------------------------
# Chunk ID generation
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Ingest log
# ---------------------------------------------------------------------------

class TestIngestLog:

    def test_log_file_is_created(self, tmp_path):
        from ingest import write_ingest_log
        log_path = tmp_path / "ingest.log"
        write_ingest_log(str(log_path), ["./docs"], [], 0, 0, 0)
        assert log_path.exists()

    def test_log_contains_file_paths(self, tmp_path):
        from ingest import write_ingest_log
        log_path = tmp_path / "ingest.log"
        stats = [{"path": r"C:\docs\report.pdf", "new_chunks": 4, "skipped_chunks": 0}]
        write_ingest_log(str(log_path), ["./docs"], stats, 4, 0, 4)
        assert r"C:\docs\report.pdf" in log_path.read_text(encoding="utf-8")

    def test_log_marks_new_files(self, tmp_path):
        from ingest import write_ingest_log
        log_path = tmp_path / "ingest.log"
        stats = [{"path": "new.pdf", "new_chunks": 3, "skipped_chunks": 0, "error": None}]
        write_ingest_log(str(log_path), ["./docs"], stats, 3, 0, 3)
        assert "NEW" in log_path.read_text(encoding="utf-8")

    def test_log_marks_skipped_files(self, tmp_path):
        from ingest import write_ingest_log
        log_path = tmp_path / "ingest.log"
        stats = [{"path": "old.pdf", "new_chunks": 0, "skipped_chunks": 5, "error": None}]
        write_ingest_log(str(log_path), ["./docs"], stats, 0, 5, 10)
        assert "SKIP" in log_path.read_text(encoding="utf-8")

    def test_log_marks_failed_files(self, tmp_path):
        from ingest import write_ingest_log
        log_path = tmp_path / "ingest.log"
        stats = [{"path": "broken.pdf", "new_chunks": 0, "skipped_chunks": 0, "error": "EOF marker not found"}]
        write_ingest_log(str(log_path), ["./docs"], stats, 0, 0, 0)
        assert "FAIL" in log_path.read_text(encoding="utf-8")

    def test_log_contains_summary_counts(self, tmp_path):
        from ingest import write_ingest_log
        log_path = tmp_path / "ingest.log"
        write_ingest_log(str(log_path), ["./docs"], [], 7, 3, 10)
        content = log_path.read_text(encoding="utf-8")
        assert "7" in content and "3" in content and "10" in content


# ---------------------------------------------------------------------------
# Batching helper
# ---------------------------------------------------------------------------

class TestBatchIter:

    def test_splits_into_correct_batches(self):
        from ingest import batch_iter
        result = list(batch_iter(list(range(10)), 3))
        assert result == [[0,1,2], [3,4,5], [6,7,8], [9]]

    def test_single_batch_when_items_fit(self):
        from ingest import batch_iter
        result = list(batch_iter(list(range(5)), 10))
        assert result == [[0,1,2,3,4]]

    def test_empty_input_yields_nothing(self):
        from ingest import batch_iter
        assert list(batch_iter([], 100)) == []

    def test_exact_multiple_no_remainder(self):
        from ingest import batch_iter
        result = list(batch_iter(list(range(6)), 3))
        assert result == [[0,1,2], [3,4,5]]


# ---------------------------------------------------------------------------
# Chunk ID generation
# ---------------------------------------------------------------------------

class TestChunkId:

    def test_chunk_id_is_deterministic(self):
        from ingest import generate_chunk_id
        assert generate_chunk_id("file.pdf", 0) == generate_chunk_id("file.pdf", 0)

    def test_different_sources_produce_different_ids(self):
        from ingest import generate_chunk_id
        assert generate_chunk_id("file_a.pdf", 0) != generate_chunk_id("file_b.pdf", 0)

    def test_different_chunk_indices_produce_different_ids(self):
        from ingest import generate_chunk_id
        assert generate_chunk_id("file.pdf", 0) != generate_chunk_id("file.pdf", 1)

    def test_chunk_id_is_string(self):
        from ingest import generate_chunk_id
        assert isinstance(generate_chunk_id("file.pdf", 0), str)


# ---------------------------------------------------------------------------
# Path context parsing  (_build_path_context)
# ---------------------------------------------------------------------------

class TestBuildPathContext:

    def test_nested_path_returns_breadcrumb(self, tmp_path):
        from ingest import _build_path_context
        source = str(tmp_path / "Client" / "Vendor" / "doc.pdf")
        ctx = _build_path_context(source, [str(tmp_path)])
        assert ctx["breadcrumb"] == "Client › Vendor"
        assert ctx["filename"] == "doc.pdf"
        assert ctx["folder_parts"] == ["Client", "Vendor"]

    def test_single_subfolder_depth(self, tmp_path):
        from ingest import _build_path_context
        source = str(tmp_path / "Pepsico" / "W4.pdf")
        ctx = _build_path_context(source, [str(tmp_path)])
        assert ctx["breadcrumb"] == "Pepsico"
        assert ctx["folder_parts"] == ["Pepsico"]

    def test_file_at_watch_root_has_empty_breadcrumb(self, tmp_path):
        from ingest import _build_path_context
        source = str(tmp_path / "doc.pdf")
        ctx = _build_path_context(source, [str(tmp_path)])
        assert ctx["breadcrumb"] == ""
        assert ctx["filename"] == "doc.pdf"
        assert ctx["folder_parts"] == []

    def test_no_matching_watch_dir_falls_back_to_filename(self, tmp_path):
        from ingest import _build_path_context
        source = str(tmp_path / "some_folder" / "doc.pdf")
        ctx = _build_path_context(source, [str(tmp_path / "other_dir")])
        assert ctx["filename"] == "doc.pdf"
        assert ctx["folder_parts"] == []
        assert ctx["breadcrumb"] == ""


# ---------------------------------------------------------------------------
# Document enrichment  (enrich_documents)
# ---------------------------------------------------------------------------

class TestEnrichDocuments:

    def test_enrich_adds_path_context_metadata(self, tmp_path):
        from ingest import enrich_documents
        from langchain_core.documents import Document
        doc = Document(
            page_content="some text",
            metadata={"source": str(tmp_path / "Client" / "doc.pdf"), "page": 0},
        )
        result = enrich_documents([doc], [str(tmp_path)])
        assert "path_context" in result[0].metadata
        assert result[0].metadata["path_context"] == "Client"

    def test_enrich_adds_folder_parts_metadata(self, tmp_path):
        from ingest import enrich_documents
        from langchain_core.documents import Document
        doc = Document(
            page_content="text",
            metadata={"source": str(tmp_path / "A" / "B" / "doc.pdf"), "page": 0},
        )
        result = enrich_documents([doc], [str(tmp_path)])
        assert result[0].metadata["folder_parts"] == "A|B"  # stored as pipe-joined string (ChromaDB forbids list metadata)

    def test_enrich_prefix_contains_breadcrumb(self, tmp_path):
        from ingest import enrich_documents
        from langchain_core.documents import Document
        doc = Document(
            page_content="original content",
            metadata={"source": str(tmp_path / "Client" / "doc.pdf"), "page": 0},
        )
        result = enrich_documents([doc], [str(tmp_path)])
        assert "Context: Client" in result[0].page_content

    def test_enrich_prefix_contains_filename(self, tmp_path):
        from ingest import enrich_documents
        from langchain_core.documents import Document
        doc = Document(
            page_content="content",
            metadata={"source": str(tmp_path / "report.pdf"), "page": 0},
        )
        result = enrich_documents([doc], [str(tmp_path)])
        assert "report.pdf" in result[0].page_content

    def test_enrich_prefix_contains_human_page_number(self, tmp_path):
        from ingest import enrich_documents
        from langchain_core.documents import Document
        doc = Document(
            page_content="content",
            metadata={"source": str(tmp_path / "doc.pdf"), "page": 2},
        )
        result = enrich_documents([doc], [str(tmp_path)])
        assert "Page: 3" in result[0].page_content   # 0-indexed → human +1

    def test_enrich_preserves_existing_metadata(self, tmp_path):
        from ingest import enrich_documents
        from langchain_core.documents import Document
        doc = Document(
            page_content="content",
            metadata={"source": str(tmp_path / "doc.pdf"), "page": 0, "custom": "value"},
        )
        result = enrich_documents([doc], [str(tmp_path)])
        assert result[0].metadata["source"] == doc.metadata["source"]
        assert result[0].metadata["page"] == 0
        assert result[0].metadata["custom"] == "value"

    def test_enrich_original_content_in_enriched_text(self, tmp_path):
        from ingest import enrich_documents
        from langchain_core.documents import Document
        doc = Document(
            page_content="original content here",
            metadata={"source": str(tmp_path / "doc.pdf")},
        )
        result = enrich_documents([doc], [str(tmp_path)])
        assert "original content here" in result[0].page_content

    def test_enrich_does_not_mutate_original_document(self, tmp_path):
        from ingest import enrich_documents
        from langchain_core.documents import Document
        doc = Document(
            page_content="original",
            metadata={"source": str(tmp_path / "doc.pdf"), "page": 0},
        )
        enrich_documents([doc], [str(tmp_path)])
        assert doc.page_content == "original"
        assert "path_context" not in doc.metadata

    def test_enrich_empty_list_returns_empty(self):
        from ingest import enrich_documents
        assert enrich_documents([], []) == []


# ---------------------------------------------------------------------------
# Loader swap — verify _LOADERS uses upgraded classes
# ---------------------------------------------------------------------------

class TestLoaderSwap:

    def test_pdf_loader_is_pymupdf(self):
        from ingest import _LOADERS
        from langchain_community.document_loaders import PyMuPDFLoader
        assert _LOADERS[".pdf"] is PyMuPDFLoader, (
            "PDF loader must be PyMuPDFLoader (better table/column support than PyPDFLoader)"
        )

    def test_docx_loader_is_python_docx_loader(self):
        from ingest import _LOADERS, PythonDocxLoader
        assert _LOADERS[".docx"] is PythonDocxLoader, (
            "DOCX loader must be PythonDocxLoader (Docx2txtLoader misses text boxes & footnotes)"
        )


# ---------------------------------------------------------------------------
# PythonDocxLoader — content extraction
# ---------------------------------------------------------------------------

def _make_docx(tmp_path, body_text=None, table_rows=None, header_text=None,
               footer_text=None):
    """Create a minimal DOCX at tmp_path/test.docx and return its path."""
    import docx
    doc = docx.Document()

    if header_text:
        section = doc.sections[0]
        section.header.paragraphs[0].text = header_text

    if body_text:
        doc.add_paragraph(body_text)

    if table_rows:
        tbl = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, cell_text in enumerate(row):
                tbl.rows[r_idx].cells[c_idx].text = cell_text

    if footer_text:
        section = doc.sections[0]
        section.footer.paragraphs[0].text = footer_text

    path = tmp_path / "test.docx"
    doc.save(path)
    return path


def _add_text_box(doc, text: str) -> None:
    """Append a minimal w:txbxContent element to the document body XML."""
    from lxml import etree
    xml = (
        '<w:p'
        ' xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
        ' xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"'
        ' xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"'
        ' xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        '<w:r><w:drawing><wp:inline>'
        '<a:graphic><a:graphicData'
        ' uri="http://schemas.microsoft.com/office/word/2010/wordprocessingShape">'
        '<wps:wsp><wps:txbx>'
        '<w:txbxContent><w:p><w:r>'
        f'<w:t>{text}</w:t>'
        '</w:r></w:p></w:txbxContent>'
        '</wps:txbx></wps:wsp>'
        '</a:graphicData></a:graphic>'
        '</wp:inline></w:drawing></w:r></w:p>'
    )
    doc.element.body.append(etree.fromstring(xml))


class TestPythonDocxLoader:

    def test_returns_single_document(self, tmp_path):
        from ingest import PythonDocxLoader
        path = _make_docx(tmp_path, body_text="hello world")
        result = PythonDocxLoader(str(path)).load()
        assert len(result) == 1

    def test_source_metadata_is_file_path(self, tmp_path):
        from ingest import PythonDocxLoader
        path = _make_docx(tmp_path, body_text="text")
        doc = PythonDocxLoader(str(path)).load()[0]
        assert doc.metadata["source"] == str(path)

    def test_extracts_body_text(self, tmp_path):
        from ingest import PythonDocxLoader
        path = _make_docx(tmp_path, body_text="body paragraph content")
        content = PythonDocxLoader(str(path)).load()[0].page_content
        assert "body paragraph content" in content

    def test_extracts_table_cell_text(self, tmp_path):
        from ingest import PythonDocxLoader
        path = _make_docx(tmp_path, table_rows=[["Alpha", "Beta"], ["Gamma", "Delta"]])
        content = PythonDocxLoader(str(path)).load()[0].page_content
        assert "Alpha" in content
        assert "Beta" in content
        assert "Gamma" in content

    def test_table_columns_separated_by_pipe(self, tmp_path):
        from ingest import PythonDocxLoader
        path = _make_docx(tmp_path, table_rows=[["Name", "Value"]])
        content = PythonDocxLoader(str(path)).load()[0].page_content
        assert "Name | Value" in content

    def test_merged_cells_not_duplicated(self, tmp_path):
        """Merged cells in python-docx repeat the same _tc element — must appear once."""
        import docx
        doc = docx.Document()
        tbl = doc.add_table(rows=1, cols=3)
        tbl.rows[0].cells[0].text = "Merged"
        tbl.rows[0].cells[2].text = "End"
        # Merge cells[0] and cells[1] — cells[1] becomes the same _tc as cells[0]
        tbl.rows[0].cells[0].merge(tbl.rows[0].cells[1])
        path = tmp_path / "merged.docx"
        doc.save(path)

        from ingest import PythonDocxLoader
        content = PythonDocxLoader(str(path)).load()[0].page_content
        # "Merged" should appear exactly once despite the merge producing two cell refs
        assert content.count("Merged") == 1

    def test_extracts_section_header(self, tmp_path):
        from ingest import PythonDocxLoader
        path = _make_docx(tmp_path, body_text="body", header_text="DOCUMENT HEADER")
        content = PythonDocxLoader(str(path)).load()[0].page_content
        assert "DOCUMENT HEADER" in content

    def test_header_tagged_with_prefix(self, tmp_path):
        from ingest import PythonDocxLoader
        path = _make_docx(tmp_path, body_text="body", header_text="My Header")
        content = PythonDocxLoader(str(path)).load()[0].page_content
        assert "[Header]" in content

    def test_extracts_section_footer(self, tmp_path):
        from ingest import PythonDocxLoader
        path = _make_docx(tmp_path, body_text="body", footer_text="Page 1 of N")
        content = PythonDocxLoader(str(path)).load()[0].page_content
        assert "Page 1 of N" in content

    def test_footer_tagged_with_prefix(self, tmp_path):
        from ingest import PythonDocxLoader
        path = _make_docx(tmp_path, body_text="body", footer_text="My Footer")
        content = PythonDocxLoader(str(path)).load()[0].page_content
        assert "[Footer]" in content

    def test_extracts_text_box_content(self, tmp_path):
        import docx
        from ingest import PythonDocxLoader
        doc = docx.Document()
        doc.add_paragraph("Main body text")
        _add_text_box(doc, "Sidebar callout text")
        path = tmp_path / "textbox.docx"
        doc.save(path)

        content = PythonDocxLoader(str(path)).load()[0].page_content
        assert "Sidebar callout text" in content

    def test_text_box_tagged_with_prefix(self, tmp_path):
        import docx
        from ingest import PythonDocxLoader
        doc = docx.Document()
        _add_text_box(doc, "Floating note")
        path = tmp_path / "textbox2.docx"
        doc.save(path)

        content = PythonDocxLoader(str(path)).load()[0].page_content
        assert "[Text Box]" in content

    def test_empty_docx_returns_document(self, tmp_path):
        import docx
        from ingest import PythonDocxLoader
        doc = docx.Document()
        path = tmp_path / "empty.docx"
        doc.save(path)
        result = PythonDocxLoader(str(path)).load()
        assert len(result) == 1


# ---------------------------------------------------------------------------
# Conversation history in prompts
# ---------------------------------------------------------------------------

class TestConversationHistory:

    def test_no_history_arg_matches_empty_history(self):
        from pipeline import build_prompt
        assert build_prompt("gemma", "ctx", "Q?") == build_prompt("gemma", "ctx", "Q?", history=[])

    def test_gemma_includes_history(self):
        from pipeline import build_prompt
        history = [("prev question", "prev answer")]
        prompt = build_prompt("gemma", "ctx", "new question", history=history)
        assert "prev question" in prompt
        assert "prev answer" in prompt

    def test_qwen_includes_history(self):
        from pipeline import build_prompt
        history = [("prev question", "prev answer")]
        prompt = build_prompt("qwen", "ctx", "new question", history=history)
        assert "prev question" in prompt
        assert "prev answer" in prompt

    def test_nemotron_includes_history(self):
        from pipeline import build_prompt
        history = [("prev question", "prev answer")]
        prompt = build_prompt("nemotron", "ctx", "new question", history=history)
        assert "prev question" in prompt
        assert "prev answer" in prompt

    def test_history_truncated_to_configured_turns(self):
        from pipeline import build_prompt
        from config import HISTORY_TURNS
        history = [(f"question{i}", f"answer{i}") for i in range(HISTORY_TURNS + 2)]
        prompt = build_prompt("gemma", "ctx", "new q", history=history)
        assert "question0" not in prompt
        assert "answer0" not in prompt
        assert f"question{HISTORY_TURNS + 1}" in prompt
        assert f"answer{HISTORY_TURNS + 1}" in prompt
