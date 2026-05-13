# Local RAG — Reference Guide
### Hardware: Intel i7 | 12 GB RAM | Intel Iris Plus (Vulkan) | Windows 11
### Models: Nemotron-3-Nano-4B · Gemma-4-E4B (MoE) · Qwen3.5-9B (GGUF Q4_K_M)

---

## What Is This System?

RAG stands for **Retrieval-Augmented Generation**. Instead of asking an AI model to answer
from memory (which causes hallucinations), you first search your own documents for relevant
text, then hand that text to the AI as context so it can answer accurately from *your* data.

The pipeline has three stages:

```
Your Documents  →  ingest.py  →  ChromaDB (vector database on disk)
                                        ↓
Your Question   →  Embed + Search  →  Top-10 Chunks
                                        ↓
                                   Cross-Encoder Reranker
                                        ↓
                                   Top-3 Chunks  →  LLM  →  Answer
```

**No cloud. No API keys. No data leaves your machine.**

---

## Architecture — Current File Layout

```
Local-RAG/
│
├── config.py          ← THE single source of truth. All settings live here.
│                         Model paths, chunk size, GPU layers, temperature — everything.
│                         Never hardcode a number in another file.
│
├── ingest.py          ← Run when you add new documents.
│                         Reads WATCH_DIRS → splits into chunks → embeds → stores in ChromaDB.
│
├── pipeline.py        ← THE BRAIN. Shared business logic for both CLI and UI.
│                         load_models()           — loads LLM + embeddings + ChromaDB
│                         query_pipeline()        — one question in, answer dict out (CLI)
│                         query_pipeline_stream() — same but streams tokens (Gradio UI)
│                         build_prompt()          — formats context + question per model family
│
├── reranker.py        ← Cross-encoder scoring layer.
│                         rerank(query, docs, top_n) — scores all retrieved docs together
│                         with the query, returns top_n sorted by relevance.
│
├── rag_query.py       ← CLI entry point (~50 lines). Arg parsing + print loop only.
│                         python rag_query.py --model nemotron
│
├── app.py             ← Gradio web UI (~200 lines). UI wiring + display formatting only.
│                         python app.py  →  http://127.0.0.1:7860
│
├── docs/              ← Drop your PDF/TXT/DOCX files here. Never delete contents.
├── chroma_db/         ← Auto-created by ingest.py. NEVER DELETE — rebuilding = full re-ingest.
├── obs_traces.db      ← Phase 3 (future): SQLite query log. Never delete. Never commit.
├── requirements.txt   ← Every Python library, with version pins.
└── tests/             ← 108 automated tests. Run: pytest tests/ -v
```

---

## 1. Hardware

| What You Have | Spec | Why It Matters |
|---|---|---|
| CPU | Intel i7 (8 logical cores) | Runs token generation. 6 threads allocated; 2 reserved for Windows. |
| RAM | 12 GB | Tight. Qwen 9B uses ~5.2 GB + ChromaDB + embeddings ≈ ~7.5 GB total. |
| GPU | Intel Iris Plus (iGPU, UMA) | Shares system RAM — no dedicated VRAM. Vulkan-enabled llama.cpp offloads some layers here to accelerate **prompt prefill**. Token generation is always CPU-bound. |

**UMA = Unified Memory Architecture.** Your GPU and CPU share the same 12 GB pool.
Setting `n_gpu_layers=99` would push the entire model onto the GPU — exhausting shared RAM
and crashing. Partial offload (8–10 layers) gives you Vulkan acceleration on prompt reading
without the OOM risk.

---

## 2. External Software (Install Before Python)

### LM Studio
Desktop app for downloading and managing GGUF model files. Provides a standard folder path
that `config.py` reads from.
- **Where it stores files:** `C:\Users\vedan\.lmstudio\models\lmstudio-community\`
- **Download:** https://lmstudio.ai

### Vulkan SDK
Low-level GPU compute library. `llama-cpp-python` is compiled with `-DGGML_VULKAN=ON` to use
the Intel iGPU for partial layer offload. Without this, Vulkan acceleration is unavailable.
- **Download:** https://vulkan.lunarg.com/sdk/home
- **You know it's working** when llama.cpp prints at startup:
  ```
  ggml_vulkan: Using Intel(R) Iris(R) Plus ... | uma: 1 | fp16: 1
  ```
  If this line is absent, Vulkan is NOT active.

### Visual Studio Build Tools 2022
Microsoft's C++ compiler (`cl.exe`) and Windows SDK. Required to compile `llama-cpp-python`
from source with the Vulkan flag. Select the **"Desktop development with C++"** workload —
this includes CMake automatically.
- **Download:** visualstudio.microsoft.com → "Build Tools for Visual Studio 2022"

### Python 3.11+
Use a virtual environment to keep project packages isolated.

---

## 3. The Three AI Models

All three are downloaded through LM Studio — multi-GB binaries, user-managed only.

**What is GGUF?** A file format created by the llama.cpp project. It packs billions of
floating-point weights into a single binary. `Q4_K_M` means 4-bit quantization, K-quant
method, Medium quality — ~4× smaller than the full-precision model, with a small quality
reduction. For local CPU inference this is the sweet spot.

| Nickname | File | Size | Architecture | GPU Layers | Best For |
|---|---|---|---|---|---|
| `nemotron` | `NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf` | 2.64 GB | Dense 4B | 10 | Default — fastest, lowest RAM |
| `gemma` | `gemma-4-E4B-it-Q4_K_M.gguf` | 4.97 GB | MoE (4B active / 27B total) | 8 | Strong instruction following |
| `qwen` | `Qwen3.5-9B-Q4_K_M.gguf` | 5.24 GB | Dense 9B | 8 | Best answer quality |

**Dense vs. MoE:**
- **Dense** — every parameter is active for every token. Qwen uses all 9B parameters per word.
- **MoE (Mixture-of-Experts)** — Gemma activates ~4B parameters per token (routing to specialist
  "experts") but loads the full ~27B weight file into RAM. Computationally lighter per token,
  heavier on RAM than its disk size implies.

**Token generation speed (approximate, this hardware):**
- Nemotron 4B: ~4–8 tokens/sec
- Gemma MoE: ~4–6 tokens/sec
- Qwen 9B: ~2–4 tokens/sec

---

## 4. Python Libraries

### RAG Stack

| Library | Why It's Here |
|---|---|
| `langchain` + `langchain-community` + `langchain-text-splitters` | `RecursiveCharacterTextSplitter` (chunks docs), `DirectoryLoader` (reads files), `Chroma` retriever wrapper. |
| `langchain-huggingface` | `HuggingFaceEmbeddings` — bridges sentence-transformers and ChromaDB. Separate package since LangChain 0.2 split integrations. |
| `chromadb` | Embedded vector database. Stores embeddings + chunk text on disk. Queries by cosine similarity in milliseconds. No server required. |
| `sentence-transformers` | Two uses: (1) runs `all-MiniLM-L6-v2` to embed text into 384-dim vectors; (2) runs the cross-encoder reranker. |
| `llama-cpp-python` | Python bindings for llama.cpp. Loads GGUF models, manages the KV cache, generates tokens. **Must be compiled with Vulkan support** — see install steps. |

### Document Loaders

| Library | Why It's Here |
|---|---|
| `pypdf` | Extracts text from PDF files page by page. |
| `cryptography` | Required by pypdf to open AES-encrypted PDFs (even password-less PDFs are often technically encrypted). |
| `docx2txt` | Extracts text from `.docx` Word documents. |

### Web UI

| Library | Why It's Here |
|---|---|
| `gradio >=5.0` | Browser-based chat UI with sources table, diagnostic panels, and token-by-token streaming. **Must be 5.x** — Gradio 4 pins an old `huggingface_hub` version that conflicts with `sentence-transformers 5.x`. |

### Testing

| Library | Why It's Here |
|---|---|
| `pytest` | Test framework. All heavy models are mocked — 108 tests run in ~2 seconds. |

---

## 5. Auto-Downloaded Models (No Manual Action)

These download automatically on first use via the HuggingFace cache
(`C:\Users\vedan\.cache\huggingface\hub\`):

| Model | Size | Used For | When Downloaded |
|---|---|---|---|
| `all-MiniLM-L6-v2` | ~22 MB | Converting text → 384-dim vectors for ChromaDB | First `python ingest.py` |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | ~90 MB | Reranker: scores (query, chunk) pairs together | First `python rag_query.py` or `python app.py` |

**Why these models?**
- `all-MiniLM-L6-v2` — small, fast, well-tested on English text. Two passages about the same
  topic will have similar vectors — that's how ChromaDB finds relevant chunks.
- `cross-encoder/ms-marco-MiniLM-L-6-v2` — trained on Microsoft's MARCO passage ranking
  dataset (real web search queries). Reads query + chunk *together* in one pass, producing a
  precise relevance score (vs. vector search which scores them separately). ~5ms per pair on CPU.

---

## 6. Key Design Decisions

| Decision | Why |
|---|---|
| **Three models in one project** | Different speed/quality tradeoffs. Nemotron for daily use, Qwen when accuracy matters. A/B comparison shows you the difference concretely. |
| **ChromaDB, not FAISS/Pinecone** | Embedded (no server), persists to disk as plain files, pure Python install — works fully offline on any laptop. |
| **Two-stage retrieval: top_k=10 → reranker → top_n=3** | Vector search is fast but approximate — scores query and chunk *separately*. The cross-encoder sees them *together*, giving much higher precision. Cast a wide net, then be selective. |
| **Partial GPU offload (8–10 layers)** | UMA iGPU shares system RAM. 0 layers wastes Vulkan; 99 layers causes OOM. Partial offload accelerates prompt prefill without exhausting RAM. |
| **`pipeline.py` as a shared layer** | CLI (`rag_query.py`) and web UI (`app.py`) need identical logic. One place to maintain means Phase 3 observability hooks get added once and work in both. |
| **`query_pipeline_stream()` for the UI** | Streaming yields tokens as generated so the answer box fills in real time. Without it the user waits 30–120 seconds in silence then sees the full answer at once. |
| **Gradio 5.x** | `sentence-transformers 5.x` requires `huggingface_hub>=1.0`. Gradio 4 pinned an incompatible older version — direct conflict. Gradio 5 removed the pin. |
| **TDD throughout** | Models take 30s to load and use 3+ GB RAM. Mocking all heavy deps keeps the test suite at ~2 seconds. Prevents regressions across phases. |

---

## 7. Installation (From Scratch)

```powershell
# 1. Install prerequisites
#    - Visual Studio Build Tools 2022 (Desktop C++ workload)
#    - Vulkan SDK from vulkan.lunarg.com
#    - LM Studio — download nemotron, gemma, qwen models

# 2. Create Python virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Install Python packages
pip install -r requirements.txt

# 4. Install llama-cpp-python WITH Vulkan (compiles from source, ~5 min)
$env:CMAKE_ARGS="-DGGML_VULKAN=on"
pip install llama-cpp-python --upgrade --force-reinstall --no-cache-dir

# 5. Add your documents
#    Edit WATCH_DIRS in config.py to point to your document folders, OR
#    drop files directly into docs/

# 6. Build the vector database (run once; re-run when you add new docs)
python ingest.py

# 7. Verify
pytest tests/ -v          # 108 tests should pass

# 8. Use it
python rag_query.py       # terminal chat
python app.py             # browser UI at http://127.0.0.1:7860
```

---

## 8. Daily Use

```powershell
# Activate environment first
.venv\Scripts\Activate.ps1

# Web UI (recommended)
python app.py

# CLI — default model (set by ACTIVE_MODEL in config.py)
python rag_query.py

# CLI — specific model
python rag_query.py --model nemotron
python rag_query.py --model qwen
python rag_query.py --model gemma

# Add new documents then re-index (only new files are processed)
python ingest.py

# Run tests
pytest tests/ -v
pytest tests/ -x          # stop on first failure
```

---

## 9. ChromaDB — What It Stores and Why

For each chunk of text, ChromaDB stores:
- **Embedding vector** — a list of 384 numbers encoding the chunk's meaning (~1.5 KB)
- **Chunk text** — the raw passage (~0.5 KB)
- **Metadata** — source filename, page number
- **Chunk ID** — a hash so re-ingestion skips already-indexed files

The chunk text is technically a duplicate of your source files, but it is required — at query
time, ChromaDB returns the actual text passages to the LLM. The embedding alone cannot be
converted back to text. Total overhead is ~2 KB per chunk; embeddings account for ~75% of that.

**Never delete `chroma_db/`.** Rebuilding it means re-ingesting all documents from scratch.
If you change the embedding model you *must* delete and rebuild — different models produce
incompatible vector spaces.

---

## 10. GPU Layer Settings

```
n_gpu_layers = 0   → CPU only; Vulkan acceleration wasted
n_gpu_layers = 99  → GPU exhausts shared RAM → system crash
```

Tuned values in `config.py`:
```
nemotron → 10 layers   (2.64 GB — lightest, most headroom)
gemma    →  8 layers   (4.97 GB on disk, more in RAM due to MoE — conservative)
qwen     →  8 layers   (5.24 GB — heaviest, most conservative)
```

Confirm Vulkan is active at startup:
```
ggml_vulkan: Using Intel(R) Iris(R) Plus ... | uma: 1 | fp16: 1
```
If this line is absent — stop and check your Vulkan SDK installation before proceeding.

---

## 11. Troubleshooting

### "Vulkan line not in startup logs"
The Vulkan SDK is not installed, or `llama-cpp-python` was not compiled with `-DGGML_VULKAN=on`.
Re-run the Vulkan install step from Section 7.

### "ImportError: llama_cpp"
The Vulkan build failed or was skipped. Re-run:
```powershell
$env:CMAKE_ARGS="-DGGML_VULKAN=on"
pip install llama-cpp-python --upgrade --force-reinstall --no-cache-dir
```

### "System freezes / OOM on Qwen or Gemma"
Reduce context window in `config.py`: `"n_ctx": 2048`. Gemma's MoE architecture uses more
RAM than its disk size implies — if running Gemma alongside ChromaDB and embeddings approaches
the 12 GB ceiling.

### "Answers are hallucinated or wrong"
- Confirm documents are in a `WATCH_DIRS` folder and `ingest.py` was run after adding them.
- Lower `temperature` to `0.0` in `LLM_CONFIG`.
- Check `RERANKER_CONFIG["enabled"]` is `True` — reranking significantly improves relevance.
- Increase `top_k` in `RETRIEVAL_CONFIG` to give the reranker more candidates.

### "gradio.exceptions.Error / theme error"
Theme must be set in `gr.Blocks(theme=...)`, not in `demo.launch()`. Gradio 5 changed this.
The current `app.py` already has the correct placement.

### "No documents found in ingest"
Check `WATCH_DIRS` in `config.py` — paths must exist and contain `.pdf`, `.txt`, or `.docx` files.

### "huggingface_hub version conflict"
You have Gradio 4 installed. Upgrade to Gradio 5:
```powershell
pip install "gradio>=5.0,<6.0" --upgrade
```

### Adding new documents
Drop files into any `WATCH_DIRS` folder and re-run `python ingest.py`.
Only new files are processed — existing vectors are preserved.

---

## 12. What "Fully Offline" Means

After initial setup, this system makes **zero network calls** during operation:

- LLM: runs locally via `llama-cpp-python` — no API key, no OpenAI, no Anthropic
- Embeddings: cached locally in `C:\Users\vedan\.cache\huggingface\hub\`
- Reranker: same HuggingFace local cache
- ChromaDB: local SQLite + binary files in `./chroma_db/`
- Gradio UI: serves at `127.0.0.1:7860` — not accessible from other machines

Your documents never leave your machine.

---

## 13. Phase Roadmap

| Phase | Status | What It Adds |
|---|---|---|
| Phase 1 — Baseline RAG | ✅ Complete | ingest, embed, retrieve, generate |
| Phase 2 — Reranking | ✅ Complete | cross-encoder scores all top_k; keeps top_n for LLM |
| Gradio UI | ✅ Complete | streaming answer, sources table, diagnostic panels |
| Phase 3 — Observability | ⏳ Next | SQLite trace log, `--traces` CLI flag |
| Phase 4 — Guardrails | ⏳ Future | PII redaction (presidio), topic relevance, confidence threshold |

---

*Built for: Intel i7 · 12 GB RAM · Intel Iris Plus (Vulkan) · Windows 11 · llama.cpp*
