# Local RAG with llama.cpp — Step-by-Step Guide
### Hardware: Intel i7 | 12GB RAM | Intel Iris Plus | Windows
### Models: Gemma-4-E4B | Nemotron-3-Nano-4B | Qwen3.5-9B (GGUF, Q4_K_M)

---

## Architecture Overview

```
Your Documents (PDF/TXT/DOCX)
        ↓
  [Chunker / Splitter]
        ↓
  [Embedding Model]          ← runs locally (sentence-transformers)
   (all-MiniLM-L6-v2)
        ↓
  [ChromaDB Vector Store]    ← on-disk, persistent
        ↓
  [Retriever] ← on query, embeds question → finds top-k chunks
        ↓
  [Prompt Builder]           ← question + retrieved context
        ↓
  [llama-cpp-python]         ← loads your .gguf model, CPU only
        ↓
       Answer
```

**No cloud. No API keys. Fully offline.**

---

## Step 1 — Environment Setup

### 1.1 Create a Python virtual environment

```bash
# In your terminal (PowerShell or CMD)
python -m venv rag-env
rag-env\Scripts\activate
```

### 1.2 Install dependencies

```bash
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
pip install chromadb
pip install sentence-transformers
pip install langchain langchain-community
pip install pypdf python-docx
pip install rich   # optional, for nicer CLI output
```

> **Note on llama-cpp-python:** The `--extra-index-url` flag installs the CPU-only wheel.
> If you compile from source you can get slight AVX2 speedups, but the pre-built wheel works.

---

## Step 2 — Project Folder Structure

```
rag-project/
├── docs/              ← put your PDFs, TXTs, DOCXs here
├── chroma_db/         ← vector store persisted here (auto-created)
├── models/            ← symlink or copy your .gguf files here
│   ├── gemma-4-E4B-it-Q4_K_M.gguf
│   ├── NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf
│   └── Qwen3.5-9B-Q4_K_M.gguf
├── ingest.py          ← Step 3: index your documents
├── rag_query.py       ← Step 4: query your RAG
└── config.py          ← model paths & settings
```

---

## Step 3 — config.py

```python
# config.py
import os

# --- Model selection ---
# Change MODEL_PATH to switch between your three models
MODELS_DIR = r"C:\path\to\your\models"   # <-- update this

AVAILABLE_MODELS = {
    "gemma":    os.path.join(MODELS_DIR, "gemma-4-E4B-it-Q4_K_M.gguf"),
    "nemotron": os.path.join(MODELS_DIR, "NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf"),
    "qwen":     os.path.join(MODELS_DIR, "Qwen3.5-9B-Q4_K_M.gguf"),
}

# Select active model
ACTIVE_MODEL = "nemotron"   # fastest on your hardware; swap to "qwen" for quality
MODEL_PATH = AVAILABLE_MODELS[ACTIVE_MODEL]

# --- LLM settings (tuned for 12GB RAM, CPU) ---
LLM_CONFIG = {
    "n_ctx":        4096,    # context window; reduce to 2048 if RAM is tight
    "n_threads":    6,       # i7 has 8 logical cores; leave 2 for OS
    "n_gpu_layers": 0,       # 0 = CPU only (Intel Iris not supported)
    "temperature":  0.1,     # low temp = more factual, better for RAG
    "max_tokens":   512,
    "verbose":      False,
}

# --- Retrieval settings ---
RETRIEVAL_CONFIG = {
    "chunk_size":    500,    # characters per chunk
    "chunk_overlap": 50,
    "top_k":         4,      # number of chunks returned per query
}

# --- Paths ---
DOCS_DIR    = "./docs"
CHROMA_DIR  = "./chroma_db"
EMBED_MODEL = "all-MiniLM-L6-v2"   # ~22MB, fast on CPU
```

---

## Step 4 — ingest.py (Index your documents)

```python
# ingest.py
"""
Run this ONCE (or whenever you add new documents) to build the vector index.
Usage:  python ingest.py
"""

import os
from config import DOCS_DIR, CHROMA_DIR, EMBED_MODEL, RETRIEVAL_CONFIG

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    DirectoryLoader,
)
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


def load_documents(docs_dir: str):
    """Load PDF, TXT, and DOCX files from docs/ folder."""
    loaders = [
        DirectoryLoader(docs_dir, glob="**/*.pdf",  loader_cls=PyPDFLoader),
        DirectoryLoader(docs_dir, glob="**/*.txt",  loader_cls=TextLoader),
        DirectoryLoader(docs_dir, glob="**/*.docx", loader_cls=Docx2txtLoader),
    ]
    docs = []
    for loader in loaders:
        try:
            loaded = loader.load()
            docs.extend(loaded)
            print(f"  Loaded {len(loaded)} chunks from {loader.glob}")
        except Exception as e:
            print(f"  Warning: {e}")
    return docs


def ingest():
    print("=== RAG Ingestion Pipeline ===\n")

    # 1. Load documents
    print(f"[1/4] Loading documents from '{DOCS_DIR}' ...")
    documents = load_documents(DOCS_DIR)
    print(f"      Total pages/documents loaded: {len(documents)}\n")

    if not documents:
        print("No documents found! Add files to the docs/ folder and re-run.")
        return

    # 2. Split into chunks
    print("[2/4] Splitting into chunks ...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=RETRIEVAL_CONFIG["chunk_size"],
        chunk_overlap=RETRIEVAL_CONFIG["chunk_overlap"],
    )
    chunks = splitter.split_documents(documents)
    print(f"      Created {len(chunks)} chunks\n")

    # 3. Load embedding model
    print(f"[3/4] Loading embedding model '{EMBED_MODEL}' ...")
    print("      (First run: downloads ~22MB — subsequent runs are instant)")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
    )
    print("      Embedding model ready\n")

    # 4. Build and persist ChromaDB
    print(f"[4/4] Building vector store at '{CHROMA_DIR}' ...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    vectorstore.persist()
    print(f"      Done! {len(chunks)} vectors stored.\n")
    print("Run 'python rag_query.py' to start querying.")


if __name__ == "__main__":
    ingest()
```

---

## Step 5 — rag_query.py (Interactive query loop)

```python
# rag_query.py
"""
Interactive RAG query loop using your local .gguf model.
Usage:  python rag_query.py
        python rag_query.py --model qwen     (override model)
"""

import argparse
import sys
from config import (
    MODEL_PATH, LLM_CONFIG, RETRIEVAL_CONFIG,
    CHROMA_DIR, EMBED_MODEL, ACTIVE_MODEL, AVAILABLE_MODELS
)

from llama_cpp import Llama
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


# --- Prompt templates per model family ---
def build_prompt(model_name: str, context: str, question: str) -> str:
    if "gemma" in model_name.lower():
        return (
            f"<start_of_turn>user\n"
            f"Use only the context below to answer the question.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION: {question}<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )
    elif "qwen" in model_name.lower():
        return (
            f"<|im_start|>system\nYou are a helpful assistant. "
            f"Answer using only the provided context.<|im_end|>\n"
            f"<|im_start|>user\nCONTEXT:\n{context}\n\nQUESTION: {question}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    else:
        # Nemotron / generic instruction format
        return (
            f"<extra_id_0>System\nAnswer using only the context provided. "
            f"If the answer is not in the context, say so.\n"
            f"<extra_id_1>User\nCONTEXT:\n{context}\n\nQUESTION: {question}\n"
            f"<extra_id_1>Assistant\n"
        )


def load_vectorstore(embeddings):
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=AVAILABLE_MODELS.keys(), default=None,
                        help="Override model (gemma | nemotron | qwen)")
    args = parser.parse_args()

    model_key  = args.model or ACTIVE_MODEL
    model_path = AVAILABLE_MODELS[model_key]

    print("=== Local RAG System ===")
    print(f"Model   : {model_key}  ({model_path})")
    print(f"Embed   : {EMBED_MODEL}")
    print(f"Context : {LLM_CONFIG['n_ctx']} tokens | Threads: {LLM_CONFIG['n_threads']}\n")

    # Load embedding model
    print("Loading embeddings ...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
    )

    # Load vector store
    print("Loading vector store ...")
    try:
        vectorstore = load_vectorstore(embeddings)
        retriever = vectorstore.as_retriever(
            search_kwargs={"k": RETRIEVAL_CONFIG["top_k"]}
        )
    except Exception as e:
        print(f"ERROR: Could not load vector store: {e}")
        print("Have you run 'python ingest.py' first?")
        sys.exit(1)

    # Load LLM
    print(f"Loading LLM (this may take 20–60s on first load) ...")
    llm = Llama(
        model_path=model_path,
        n_ctx=LLM_CONFIG["n_ctx"],
        n_threads=LLM_CONFIG["n_threads"],
        n_gpu_layers=LLM_CONFIG["n_gpu_layers"],
        verbose=LLM_CONFIG["verbose"],
    )
    print("Ready!\n")
    print("Type your question and press Enter. Type 'quit' to exit.\n")
    print("-" * 60)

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

        # Retrieve relevant chunks
        docs = retriever.get_relevant_documents(question)
        context = "\n\n---\n\n".join([d.page_content for d in docs])

        # Show sources
        print("\n[Sources retrieved]")
        for i, doc in enumerate(docs, 1):
            src = doc.metadata.get("source", "unknown")
            pg  = doc.metadata.get("page", "")
            print(f"  {i}. {src}" + (f" (page {pg})" if pg else ""))

        # Build prompt
        prompt = build_prompt(model_key, context, question)

        # Generate answer
        print("\nAssistant: ", end="", flush=True)
        response = llm(
            prompt,
            max_tokens=LLM_CONFIG["max_tokens"],
            temperature=LLM_CONFIG["temperature"],
            stop=["<end_of_turn>", "<|im_end|>", "<extra_id_1>"],
            echo=False,
        )
        answer = response["choices"][0]["text"].strip()
        print(answer)
        print("-" * 60)


if __name__ == "__main__":
    main()
```

---

## Step 6 — Run It

```bash
# 1. Activate your environment
rag-env\Scripts\activate

# 2. Add some documents to docs/
#    (copy your PDFs, TXTs, DOCXs there)

# 3. Ingest (build the vector index)
python ingest.py

# 4. Query!
python rag_query.py

# To use a specific model:
python rag_query.py --model qwen
python rag_query.py --model nemotron
python rag_query.py --model gemma
```

---

## Model Selection Guide (Your 3 Models)

| Model | RAM Usage | Speed (CPU) | Best For |
|---|---|---|---|
| `Nemotron-3-Nano-4B` | ~3.5 GB | ⚡ Fastest | Quick lookups, summaries |
| `Gemma-4-E4B` | ~3.5 GB | ⚡ Fast | Instruction-following, Q&A |
| `Qwen3.5-9B` | ~6.5 GB | 🐢 Slower | Complex reasoning, best quality |

**Recommendation:** Start with `nemotron` for speed. Switch to `qwen` when answer quality matters.

---

## Troubleshooting

### "ImportError: llama_cpp"
```bash
pip uninstall llama-cpp-python
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

### "OOM / System freezes on Qwen3.5-9B"
Reduce context in `config.py`:
```python
"n_ctx": 2048   # down from 4096
```

### "Answers are hallucinated / wrong"
- Make sure docs are in `docs/` and you re-ran `ingest.py`
- Lower `temperature` to `0.0` in config
- Increase `top_k` to `6` to retrieve more context

### "Slow token generation"
This is expected on CPU-only. Rough speed estimates on your i7:
- Nemotron 4B: ~4–8 tokens/sec
- Qwen 9B: ~2–4 tokens/sec

### Adding new documents later
Just drop new files in `docs/` and re-run `python ingest.py`. ChromaDB will update.

---

## Optional Enhancements (Next Steps)

1. **Web UI** — wrap `rag_query.py` with `gradio` for a browser interface:
   ```bash
   pip install gradio
   ```

2. **Multiple collections** — separate ChromaDB collections for different doc sets (work docs, personal notes, etc.)

3. **Streaming output** — add `stream=True` to the `llm()` call for token-by-token streaming

4. **Metadata filtering** — filter retrieval by document type or date using ChromaDB's `where` clause

---

*Built for: Intel i7 | 12GB RAM | Intel Iris Plus | Windows | llama.cpp CPU backend*
