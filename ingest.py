# ingest.py
#
# PURPOSE: Read all documents from WATCH_DIRS, break them into small chunks,
# convert each chunk into a numerical vector (embedding), and store everything
# in ChromaDB so rag_query.py can search it later.
#
# Run this once to set up the database, then re-run whenever you add new files.
# Only NEW files are processed on re-runs — already-indexed files are skipped.
# A detailed log of every file found is written to ingest.log after each run.
#
# Usage:  python ingest.py


import hashlib                    # built-in: used to generate stable unique IDs
import os                         # built-in: file system operations (walk, path joins)
from collections import defaultdict  # built-in: a dictionary that auto-initialises missing keys to 0
from datetime import datetime     # built-in: used to timestamp the ingest log

# Import all our settings from the single config file
from config import (
    WATCH_DIRS,         # list of parent directories to index
    CHROMA_DIR,         # where to store/read the vector database
    EMBED_MODEL,        # name of the sentence-embedding model
    RETRIEVAL_CONFIG,   # chunk_size, chunk_overlap settings
    INGEST_LOG,         # path to write the log file
    INGEST_BATCH_SIZE,  # how many chunks to write to ChromaDB per call
    GUARDRAILS_CONFIG,  # for scrub_pii_at_ingest flag
)
from guardrails import scrub_documents

# RecursiveCharacterTextSplitter: splits long text into overlapping chunks.
# "Recursive" means it tries to split on paragraphs first, then sentences,
# then words — whatever keeps chunks closest to the target size.
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Document loaders — each one knows how to open a specific file format
# and return a list of LangChain Document objects (text + metadata).
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader

# Chroma: the Python interface to our ChromaDB vector database
from langchain_chroma import Chroma

# HuggingFaceEmbeddings: downloads and runs the sentence-embedding model locally.
# It converts text strings into fixed-length numerical vectors.
from langchain_huggingface import HuggingFaceEmbeddings


# =============================================================================
# CUSTOM DOCX LOADER  (replaces Docx2txtLoader)
# =============================================================================

class PythonDocxLoader:
    """
    DOCX loader using python-docx.

    Extracts content that Docx2txtLoader silently drops:
      - Tables with preserved row/column structure (pipe-separated)
      - Floating text boxes (w:txbxContent)
      - Footnotes (via footnotes.xml relationship)
      - Section headers and footers

    Returns a single LangChain Document per file.
    """

    def __init__(self, file_path: str) -> None:
        self.file_path = file_path

    def load(self) -> list:
        import docx
        from lxml import etree
        from langchain_core.documents import Document as LCDoc

        doc  = docx.Document(self.file_path)
        W    = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        ns   = {"w": W}
        parts: list[str] = []

        # --- Headers (per section) ---
        for section in doc.sections:
            for para in section.header.paragraphs:
                t = para.text.strip()
                if t:
                    parts.append(f"[Header] {t}")

        # --- Body paragraphs ---
        for para in doc.paragraphs:
            t = para.text.strip()
            if t:
                parts.append(t)

        # --- Tables: pipe-separated columns, merged cells deduplicated ---
        for table in doc.tables:
            for row in table.rows:
                seen_tc: set = set()
                cells: list[str] = []
                for cell in row.cells:
                    if cell._tc not in seen_tc:
                        seen_tc.add(cell._tc)
                        cells.append(cell.text.strip())
                row_text = " | ".join(cells)
                if row_text.strip(" |"):
                    parts.append(row_text)

        # --- Floating text boxes (w:txbxContent anywhere in body XML) ---
        for txbx in doc.element.findall(".//w:txbxContent", ns):
            texts = [t.text for t in txbx.findall(".//w:t", ns) if t.text]
            combined = " ".join(texts).strip()
            if combined:
                parts.append(f"[Text Box] {combined}")

        # --- Footnotes (footnotes.xml part, if present) ---
        try:
            for rel in doc.part.rels.values():
                if "footnote" in rel.reltype.lower():
                    root = etree.fromstring(rel.target_part.blob)
                    for fn in root.findall(f"{{{W}}}footnote"):
                        fn_id = fn.get(f"{{{W}}}id", "")
                        if fn_id in ("-1", "0"):
                            continue  # separator / continuation marks
                        texts = [t.text for t in fn.findall(f".//{{{W}}}t") if t.text]
                        combined = "".join(texts).strip()
                        if combined:
                            parts.append(f"[Footnote] {combined}")
                    break
        except Exception:
            pass

        # --- Footers (per section) ---
        for section in doc.sections:
            for para in section.footer.paragraphs:
                t = para.text.strip()
                if t:
                    parts.append(f"[Footer] {t}")

        return [LCDoc(
            page_content="\n\n".join(parts),
            metadata={"source": self.file_path},
        )]


# A dictionary mapping each supported file extension to its loader class.
# When we find a file, we look up its extension here to know how to open it.
_LOADERS = {".pdf": PyMuPDFLoader, ".txt": TextLoader, ".docx": PythonDocxLoader}


# =============================================================================
# PATH CONTEXT HELPERS
# =============================================================================

def _build_path_context(source_path: str, watch_dirs: list) -> dict:
    """
    Parse source_path relative to the nearest WATCH_DIR root.

    Returns a dict:
      folder_parts : list of folder names between the watch_dir and the file
      filename     : just the filename with extension
      breadcrumb   : "Folder1 › Folder2" string (empty if file is at the root)
    """
    from pathlib import Path
    p = Path(source_path)

    best_root = None
    best_rel  = None
    for wd in watch_dirs:
        wd_path = Path(wd)
        try:
            rel = p.relative_to(wd_path)
            # Prefer the most specific (longest) matching watch_dir
            if best_root is None or len(str(wd_path)) > len(str(best_root)):
                best_root = wd_path
                best_rel  = rel
        except ValueError:
            continue

    if best_rel is None:
        return {"folder_parts": [], "filename": p.name, "breadcrumb": ""}

    parts        = list(best_rel.parts)
    filename     = parts[-1]
    folder_parts = parts[:-1]
    breadcrumb   = " › ".join(folder_parts)
    return {"folder_parts": folder_parts, "filename": filename, "breadcrumb": breadcrumb}


def enrich_documents(docs: list, watch_dirs: list) -> list:
    """
    Enrich each document with path-derived context before chunking.

    Two changes per document:
      A) Metadata — adds:
           path_context  : breadcrumb string e.g. "Pepsico › VenusGeo-Consultants"
           folder_parts  : list e.g. ["Pepsico", "VenusGeo-Consultants"]
      B) Content prefix — prepends a plain-text header to page_content:
           [Context: Pepsico › VenusGeo-Consultants | Document: W4_2024.pdf | Page: 2]

    The prefix is embedded alongside the text so similarity search picks up
    organisational context (e.g. "Pepsico" matches a query about Pepsico docs).

    Returns a new list — original Document objects are not mutated.
    """
    from pathlib import Path
    from langchain_core.documents import Document as LCDoc

    enriched = []
    for doc in docs:
        ctx = _build_path_context(doc.metadata.get("source", ""), watch_dirs)

        # Build the prefix line
        prefix_parts = []
        if ctx["breadcrumb"]:
            prefix_parts.append(f"Context: {ctx['breadcrumb']}")
        prefix_parts.append(f"Document: {ctx['filename']}")
        raw_page = doc.metadata.get("page", "")
        if raw_page != "":
            prefix_parts.append(f"Page: {int(raw_page) + 1}")
        prefix = "[" + " | ".join(prefix_parts) + "]\n\n"

        new_meta = dict(doc.metadata)
        new_meta["path_context"] = ctx["breadcrumb"]
        new_meta["folder_parts"] = "|".join(ctx["folder_parts"])  # ChromaDB forbids empty/list metadata

        enriched.append(LCDoc(
            page_content=prefix + doc.page_content,
            metadata=new_meta,
        ))
    return enriched


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def batch_iter(items: list, batch_size: int):
    """
    Split a list into smaller batches and yield one batch at a time.

    Example: batch_iter([1,2,3,4,5], 2)  →  [1,2], [3,4], [5]

    This is a Python "generator" — the 'yield' keyword means it produces
    one batch on demand rather than building every batch upfront in memory.
    That is important when items contains tens of thousands of chunks.
    """
    # range(start, stop, step): generate indices 0, batch_size, 2*batch_size, ...
    for i in range(0, len(items), batch_size):
        # items[i : i + batch_size] is Python slice notation —
        # it returns elements from index i up to (but not including) i+batch_size.
        yield items[i : i + batch_size]


def load_documents(docs_dir: str) -> tuple:
    """
    Walk an entire directory tree and load every supported file one at a time.

    Returns a tuple: (docs, file_log)
      docs     — flat list of LangChain Document objects (one per PDF page, etc.)
      file_log — list of dicts recording what happened to each file:
                 {"path": ..., "status": "loaded"|"error", "doc_count": ..., "error": ...}

    Why not use LangChain's DirectoryLoader?
    Because DirectoryLoader stops the entire batch if one file throws an error.
    Our approach loads each file individually so one bad PDF never blocks the rest.
    """
    docs = []       # will hold every successfully loaded Document object
    file_log = []   # will hold one status record per file we attempted

    # os.walk() traverses a directory tree top-down.
    # Each iteration gives us:
    #   root  — the current folder path (a string)
    #   dirs  — list of sub-folder names inside root
    #   files — list of file names inside root
    for root, dirs, files in os.walk(docs_dir):

        # Sort sub-folders and skip any that start with "." (hidden folders like .git).
        # Modifying dirs[:] in-place tells os.walk which sub-folders to descend into.
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))

        # Process files in alphabetical order for consistent, predictable output.
        for fname in sorted(files):

            # os.path.splitext("report.pdf") returns ("report", ".pdf")
            # We take [1] (the extension) and lower() it so ".PDF" == ".pdf".
            ext = os.path.splitext(fname)[1].lower()

            # Look up which loader handles this extension.
            # .get() returns None if the extension is not in our dictionary.
            loader_cls = _LOADERS.get(ext)

            # If the file type is not supported (e.g. .xlsx, .jpg), skip it.
            if loader_cls is None:
                continue

            # Build the full absolute path to this file.
            fpath = os.path.join(root, fname)

            # Try to load the file.  If anything goes wrong, catch the error,
            # record it in the log, and continue to the next file.
            try:
                # loader_cls(fpath) creates a loader instance for this specific file.
                # .load() reads the file and returns a list of Document objects.
                # A multi-page PDF returns one Document per page.
                loaded = loader_cls(fpath).load()

                # Add all the Document objects from this file to our master list.
                docs.extend(loaded)

                # Record success in the file log.
                file_log.append({
                    "path": fpath,
                    "status": "loaded",
                    "doc_count": len(loaded),  # number of pages/sections extracted
                    "error": None,
                })

                print(f"    OK   {fpath}  ({len(loaded)} page(s))")

            except Exception as e:
                # Something went wrong (encrypted PDF, corrupted file, etc.).
                # str(e) converts the Python error object into a readable message.
                file_log.append({
                    "path": fpath,
                    "status": "error",
                    "doc_count": 0,
                    "error": str(e),
                })
                print(f"    FAIL {fpath}: {e}")

    # Return both the collected documents and the per-file status log.
    return docs, file_log


def generate_chunk_id(source: str, chunk_index: int) -> str:
    """
    Create a short, stable, unique ID for one chunk of one document.

    We use this ID to check whether a chunk is already in ChromaDB so we
    can skip it on re-runs (incremental indexing).

    How it works:
      1. Build a string like  "C:\\docs\\report.pdf::3"  (path + chunk number).
      2. Run MD5 on it — MD5 is a hash function that turns any text into a
         fixed 32-character hex string.  Same input ALWAYS gives same output.
      3. Return that hex string as the ID.

    MD5 is not used for security here — just as a compact, stable fingerprint.
    """
    # .encode() converts the string to bytes, which hashlib requires.
    # .hexdigest() returns the hash as a human-readable hex string like "a3f9b2c1..."
    return hashlib.md5(f"{source}::{chunk_index}".encode()).hexdigest()


def get_existing_ids(chroma_dir: str) -> set:
    """
    Ask ChromaDB for the IDs of every chunk it has already stored.

    We compare these against new chunk IDs to skip files already indexed.
    Returns an empty set if the database doesn't exist yet (first run).
    """
    # If the ChromaDB folder doesn't exist yet, there's nothing to query.
    if not os.path.exists(chroma_dir):
        return set()

    try:
        import chromadb  # the low-level ChromaDB client library

        # PersistentClient opens (or creates) a ChromaDB database at the given path.
        client = chromadb.PersistentClient(chroma_dir)

        # LangChain always stores documents in a collection named "langchain".
        # A "collection" in ChromaDB is like a table in a regular database.
        collection = client.get_collection("langchain")

        # collection.get() fetches records.  include=[] means "return IDs only,
        # no vectors or text" — this is fast even with tens of thousands of records.
        # We wrap the list of IDs in a set() for O(1) lookup speed later.
        return set(collection.get(include=[])["ids"])

    except Exception:
        # If anything goes wrong (empty DB, wrong collection name, etc.),
        # treat it as "nothing indexed yet" and return an empty set.
        return set()


def write_ingest_log(
    log_path: str,        # where to write the log file
    watch_dirs: list,     # the list of directories that were scanned
    file_stats: list,     # one dict per file with new_chunks/skipped_chunks/error
    total_new: int,       # total number of new chunks written to ChromaDB
    total_skipped: int,   # total number of chunks already in ChromaDB
    total_vectors: int,   # grand total of vectors now in ChromaDB
) -> None:
    """
    Write a plain-text log file listing every file and its outcome:
      [NEW ]  — file was indexed for the first time this run
      [SKIP]  — file was already in ChromaDB, no work needed
      [FAIL]  — file could not be loaded (error message shown)
    """

    # Count how many files fall into each category for the summary header.
    # sum(1 for s in file_stats if <condition>) counts matching items — this is
    # a "generator expression" inside sum(), a concise Python pattern.
    n_new  = sum(1 for s in file_stats if s["new_chunks"] > 0)
    n_skip = sum(1 for s in file_stats if s["new_chunks"] == 0 and not s.get("error"))
    n_fail = sum(1 for s in file_stats if s.get("error"))

    # Build the log as a list of text lines, then join them at the end.
    # This is faster than concatenating strings one by one with +=.
    lines = [
        # datetime.now() returns current date+time; strftime formats it as a string.
        f"=== Ingest Run: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===",
        "",
        "Directories scanned:",
    ]

    # Add each scanned directory on its own indented line.
    for d in watch_dirs:
        lines.append(f"  {d}")

    lines += [
        "",
        # f-string with multiple variables in one line for the summary.
        f"Files found: {len(file_stats)}  "
        f"({n_new} new, {n_skip} already indexed, {n_fail} failed)",
        "",
    ]

    # Add one entry per file, sorted alphabetically by path.
    # sorted(..., key=lambda s: s["path"]) sorts the list using each dict's "path" value.
    for stat in sorted(file_stats, key=lambda s: s["path"]):

        # Decide the tag and detail text based on what happened to this file.
        if stat.get("error"):
            # .get("error") returns None (falsy) if the key doesn't exist,
            # so this branch only runs when there actually was an error.
            tag    = "FAIL"
            detail = stat["error"][:80]   # truncate long error messages to 80 chars
        elif stat["new_chunks"] > 0:
            tag    = "NEW "               # trailing space so all tags are 4 chars wide
            detail = f"{stat['new_chunks']} chunk(s)"
        else:
            tag    = "SKIP"
            detail = f"{stat['skipped_chunks']} chunk(s) already indexed"

        # Two lines per file: the tag+path, then indented detail.
        lines.append(f"  [{tag}]  {stat['path']}")
        lines.append(f"          {detail}")

    # Footer with totals.
    lines += [
        "",
        f"Chunks: {total_new} new indexed, {total_skipped} skipped",
        f"Total vectors in ChromaDB: {total_vectors}",
        "",
    ]

    # Open the log file for writing ("w" mode overwrites any existing file).
    # encoding="utf-8" handles international characters in file paths.
    with open(log_path, "w", encoding="utf-8") as f:
        # "\n".join(lines) concatenates all lines with a newline between each.
        f.write("\n".join(lines))

    print(f"      Log written → {log_path}")


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def ingest() -> None:
    """
    Full ingestion pipeline — the four steps that turn raw documents into
    a searchable vector database:
      1. Load documents from all WATCH_DIRS
      2. Split documents into small, overlapping chunks
      3. Generate IDs and filter out already-indexed chunks
      4. Embed new chunks and write them to ChromaDB in batches
    """

    # Print a decorative banner so the user knows the script started.
    print("=" * 52)
    print("   RAG Ingestion Pipeline")
    print("=" * 52 + "\n")

    # -------------------------------------------------------------------------
    # STEP 1: Load documents from every directory in WATCH_DIRS
    # -------------------------------------------------------------------------

    # len(WATCH_DIRS) counts how many directories we have.
    # The ternary expression chooses "directory" vs "directories" for grammar.
    print(f"[1/4] Loading documents from {len(WATCH_DIRS)} "
          f"director{'y' if len(WATCH_DIRS) == 1 else 'ies'} ...")

    all_docs: list = []       # all Document objects from every directory
    all_file_logs: list = []  # all per-file status records from every directory

    for watch_dir in WATCH_DIRS:

        # Create the directory if it doesn't exist yet.
        # exist_ok=True means "don't error if it already exists".
        os.makedirs(watch_dir, exist_ok=True)

        print(f"  → {watch_dir}")

        # load_documents returns (docs, file_log) — we unpack them directly.
        docs, file_log = load_documents(watch_dir)

        # extend() appends all items from docs into all_docs (unlike append()
        # which would add the list itself as a single nested element).
        all_docs.extend(docs)
        all_file_logs.extend(file_log)

    # Count successes and failures across all directories for the summary line.
    n_loaded = sum(1 for fl in all_file_logs if fl["status"] == "loaded")
    n_failed = sum(1 for fl in all_file_logs if fl["status"] == "error")
    print(f"      {n_loaded} file(s) loaded, {n_failed} failed, "
          f"{len(all_docs)} total pages/docs\n")

    # If nothing loaded at all, write the log (showing all failures) and stop.
    if not all_docs:
        print("ERROR: No documents loaded from any WATCH_DIRS.")
        # Build a file_stats list containing only the failed files.
        failed_stats = [
            {"path": fl["path"], "new_chunks": 0, "skipped_chunks": 0, "error": fl["error"]}
            for fl in all_file_logs if fl["status"] == "error"
        ]
        write_ingest_log(INGEST_LOG, WATCH_DIRS, failed_stats, 0, 0, 0)
        return  # exit the function early — nothing more to do

    # -------------------------------------------------------------------------
    # STEP 1b: Redact PII from document text before it enters the vector store
    # -------------------------------------------------------------------------

    if GUARDRAILS_CONFIG.get("scrub_pii_at_ingest"):
        print("[1b/4] Scrubbing PII from document text ...")
        all_docs = scrub_documents(all_docs)
        print(f"      {len(all_docs)} docs scanned for PII\n")

    # -------------------------------------------------------------------------
    # STEP 2: Split documents into chunks
    # -------------------------------------------------------------------------

    print("[2/4] Splitting into chunks ...")

    # Create the text splitter with our configured chunk size and overlap.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=RETRIEVAL_CONFIG["chunk_size"],      # target characters per chunk
        chunk_overlap=RETRIEVAL_CONFIG["chunk_overlap"], # characters shared between adjacent chunks
    )

    # split_documents() takes our list of Documents and returns a (usually much longer)
    # list of smaller Document objects — one per chunk.
    # Each chunk inherits the metadata (source file path, page number) from its parent.
    chunks = splitter.split_documents(all_docs)
    print(f"      {len(chunks)} chunks total")

    # -------------------------------------------------------------------------
    # STEP 2b: Enrich every chunk with path-derived context
    # Done AFTER splitting so the prefix appears in every chunk's embedding,
    # not just the first chunk of each page.
    # -------------------------------------------------------------------------

    chunks = enrich_documents(chunks, WATCH_DIRS)
    print(f"      {len(chunks)} chunks enriched with path context\n")

    # -------------------------------------------------------------------------
    # STEP 3: Generate IDs and find which chunks are already in ChromaDB
    # -------------------------------------------------------------------------

    # We assign each chunk a stable ID based on its source file and position.
    # This lets us check on the next run whether a chunk is already indexed.

    source_counters: dict = {}  # tracks how many chunks we've seen per source file
    all_ids = []                # will hold one ID string per chunk

    for chunk in chunks:
        # metadata["source"] is the file path — set automatically by the loaders.
        src = chunk.metadata.get("source", "unknown")

        # How many chunks have we already assigned from this source file?
        idx = source_counters.get(src, 0)

        # Increment the counter for this source file.
        source_counters[src] = idx + 1

        # Generate the ID: e.g. MD5("C:\docs\report.pdf::3")
        all_ids.append(generate_chunk_id(src, idx))

    # Fetch the set of IDs already stored in ChromaDB.
    existing_ids = get_existing_ids(CHROMA_DIR)

    # Count new vs already-indexed chunks per source file.
    # defaultdict(int) automatically initialises missing keys to 0, so
    # file_new["some_file.pdf"] += 1 works even on the first time we see that file.
    file_new: dict     = defaultdict(int)
    file_skipped: dict = defaultdict(int)

    # zip(chunks, all_ids) pairs each chunk with its corresponding ID.
    for chunk, id_ in zip(chunks, all_ids):
        src = chunk.metadata.get("source", "unknown")
        if id_ in existing_ids:
            file_skipped[src] += 1   # this chunk is already in ChromaDB
        else:
            file_new[src] += 1       # this chunk is new and needs to be indexed

    # Build the file_stats list that write_ingest_log will use.
    # Start with all successfully loaded files.
    loaded_paths = {fl["path"] for fl in all_file_logs if fl["status"] == "loaded"}
    file_stats = [
        {
            "path": p,
            "new_chunks": file_new[p],         # 0 if all chunks already exist
            "skipped_chunks": file_skipped[p], # 0 if all chunks are new
            "error": None,
        }
        for p in sorted(loaded_paths)
    ]

    # Append entries for files that failed to load (they have no chunks at all).
    for fl in all_file_logs:
        if fl["status"] == "error":
            file_stats.append({
                "path": fl["path"],
                "new_chunks": 0,
                "skipped_chunks": 0,
                "error": fl["error"],
            })

    # Build the filtered list of only new (chunk, id) pairs.
    # This is a list comprehension — a compact way to build a list with a condition.
    new_pairs = [(c, id_) for c, id_ in zip(chunks, all_ids) if id_ not in existing_ids]

    # Sum up totals for the log.
    total_new     = sum(s["new_chunks"]     for s in file_stats)
    total_skipped = sum(s["skipped_chunks"] for s in file_stats)

    # If every chunk is already in ChromaDB, write the log and stop.
    if not new_pairs:
        print("All documents already indexed — nothing new to add.")
        write_ingest_log(INGEST_LOG, WATCH_DIRS, file_stats, 0, total_skipped,
                         len(existing_ids))
        return

    # zip(*new_pairs) is the "unzip" trick — it transposes a list of (chunk, id)
    # pairs into two separate tuples: (chunk1, chunk2, ...) and (id1, id2, ...).
    new_chunks, new_ids = zip(*new_pairs)

    print(f"      {len(new_chunks)} new chunk(s) to index"
          + (f", {total_skipped} already indexed (skipped)" if total_skipped else "") + "\n")

    # -------------------------------------------------------------------------
    # STEP 4: Embed and store new chunks
    # -------------------------------------------------------------------------

    print(f"[3/4] Loading embedding model '{EMBED_MODEL}' ...")

    # HuggingFaceEmbeddings downloads the model on first run (~22 MB),
    # then caches it locally so subsequent runs are instant.
    # device="cpu" means we run the embedding model on the CPU, not the GPU.
    # Embedding is fast enough on CPU and avoids competing for RAM with the LLM.
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
    )
    print("      Embedding model ready\n")

    print(f"[4/4] Writing to vector store at '{CHROMA_DIR}' ...")

    # Open (or create) the ChromaDB collection at the configured directory.
    # This does NOT load the whole database into RAM — it just opens a connection.
    vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)

    # Convert the tuples back to plain lists — ChromaDB requires lists, not tuples.
    chunks_list = list(new_chunks)
    ids_list    = list(new_ids)

    # Calculate how many batches we need using ceiling division.
    # e.g. 24002 chunks / 500 per batch = 48.004 → rounds up to 49 batches.
    total_batches = (len(chunks_list) + INGEST_BATCH_SIZE - 1) // INGEST_BATCH_SIZE

    # enumerate(..., start=1) gives us (1, batch1), (2, batch2), ... so we can
    # print "Batch 1/49", "Batch 2/49" etc.
    # zip(...) pairs each chunk batch with its corresponding ID batch.
    for i, (doc_batch, id_batch) in enumerate(
        zip(batch_iter(chunks_list, INGEST_BATCH_SIZE),
            batch_iter(ids_list,    INGEST_BATCH_SIZE)),
        start=1,
    ):
        print(f"      Batch {i}/{total_batches} ({len(doc_batch)} chunks) ...")

        # add_documents() converts each chunk to a vector using the embedding model,
        # then stores (vector + original text + metadata + id) in ChromaDB.
        # Providing ids= means ChromaDB won't create duplicates on re-runs.
        vectorstore.add_documents(doc_batch, ids=id_batch)

    # Total vectors = what was already there + what we just added.
    total_vectors = len(existing_ids) + len(new_chunks)

    # Write the full per-file log.
    write_ingest_log(INGEST_LOG, WATCH_DIRS, file_stats, total_new, total_skipped,
                     total_vectors)

    print(f"\n{'=' * 52}")
    print(f"  Done! {len(new_chunks)} new vectors added ({total_vectors} total).")
    print(f"  Check ingest.log for full file-by-file breakdown.")
    print(f"  Run: python rag_query.py")
    print(f"{'=' * 52}\n")


# =============================================================================
# ENTRY POINT
# =============================================================================

# Python sets __name__ to "__main__" only when you run this file directly
# (e.g.  python ingest.py).  When another file imports ingest.py, __name__
# is set to "ingest" instead, so ingest() does NOT run automatically.
# This pattern lets us import load_documents() in tests without triggering
# the full pipeline.
if __name__ == "__main__":
    ingest()
