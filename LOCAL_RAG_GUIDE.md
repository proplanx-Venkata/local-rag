# Local RAG — Reference Guide
### Note: All tests were performed with this machine config which in your case *will* differ
### Hardware: Intel i7 | 12 GB RAM | Intel Iris Plus (Vulkan) | Windows 11   
### Models: Nemotron-3-Nano-4B · Gemma-4-E4B (MoE) · Qwen3.5-9B (GGUF Q4_K_M)
### Status: Phase 5 (fine-tuning) files complete — 186 tests green

---

## What Is This System?

RAG stands for **Retrieval-Augmented Generation**. Instead of asking an AI model to answer
from memory (which causes hallucinations), you first search your own documents for relevant
text, then hand that text to the AI as context so it can answer accurately from *your* data.

The pipeline has four layers:

```
Your Documents  →  ingest.py  →  ChromaDB (vector database on disk)
                                        ↓
Your Question   →  [Guardrail: PII redact + topic check]
                                        ↓
                   Embed + Search  →  Top-15 Chunks
                                        ↓
                                   Cross-Encoder Reranker
                                        ↓
                                   Top-5 Chunks  →  LLM  →  Answer
                                        ↓
                   [Guardrail: confidence check]  →  SQLite trace log
```

**No cloud. No API keys. No data leaves your machine.**

---

## Architecture — Current File Layout

```
Local-RAG/
│
├── config.py          ← THE single source of truth. All settings live here.
│                         Model paths, chunk size, GPU layers, temperature,
│                         GUARDRAILS_CONFIG, OBSERVABILITY_CONFIG — everything.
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
│                         Automatically calls log_trace() on every query.
│
├── reranker.py        ← Cross-encoder scoring layer (Phase 2).
│                         rerank(query, docs, top_n) — scores all retrieved docs together
│                         with the query, returns top_n sorted by relevance.
│
├── observability.py   ← SQLite trace logger (Phase 3).
│                         init_db()    — create obs_traces.db table (call at startup)
│                         log_trace()  — insert one query record
│                         get_traces() — return recent records as list of dicts
│
├── guardrails.py      ← Safety checks (Phase 4).
│                         check_input()  — PII redaction + topic relevance (before retrieval)
│                         check_output() — confidence threshold warning (after generation)
│
├── rag_query.py       ← CLI entry point. Arg parsing + print loop only.
│                         python rag_query.py                  (interactive chat)
│                         python rag_query.py --model qwen     (override model)
│                         python rag_query.py --traces         (show last 10 logged queries)
│                         python rag_query.py --traces --n 25  (show last 25)
│
├── app.py             ← Gradio web UI. UI wiring + display formatting only.
│                         python app.py  →  http://127.0.0.1:7860
│
├── finetune.py        ← Phase 5: QLoRA fine-tuning via Unsloth.
│                         python finetune.py               (3-epoch full run)
│                         python finetune.py --epochs 1    (quick validation)
│                         python finetune.py --model gemma (OOM fallback)
│                         Output: ./finetuned_adapter/
│
├── merge_and_export.py← Phase 5: Merge LoRA adapter + export to GGUF.
│                         Run AFTER finetune.py. Update convert_script path first.
│                         Output: ./models_finetuned/qwen3.5-9b-rag-finetuned-Q4_K_M.gguf
│
├── training_data.json ← 51 Alpaca-format Q&A samples for fine-tuning.
│
├── docs/              ← Drop your PDF/TXT/DOCX files here. Never delete contents.
├── chroma_db/         ← Auto-created by ingest.py. NEVER DELETE — rebuilding = full re-ingest.
├── finetuned_adapter/ ← LoRA adapter output from finetune.py. Never commit (large).
├── finetuned_merged/  ← Merged HF model from merge_and_export.py. Never commit (large).
├── models_finetuned/  ← Fine-tuned GGUF output. Never commit (large).
├── obs_traces.db      ← Auto-created SQLite query log. Never delete. Never commit.
├── requirements.txt   ← Every Python library, with version pins.
└── tests/             ← 186 automated tests. Run: pytest tests/ -v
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
- **Where it stores files:** `C:\Users\YOUR_USERNAME\.lmstudio\models\lmstudio-community\`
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
| `sentence-transformers` | Two uses: (1) runs `BAAI/bge-small-en-v1.5` to embed text into 384-dim vectors; (2) runs the cross-encoder reranker. |
| `llama-cpp-python` | Python bindings for llama.cpp. Loads GGUF models, manages the KV cache, generates tokens. **Must be compiled with Vulkan support** — see install steps. |

### Document Loaders

| Library | Why It's Here |
|---|---|
| `pymupdf` | Extracts text from PDFs using the MuPDF engine. Replaces `pypdf` — reconstructs reading order from glyph positions, producing correct table text and multi-column layout. |
| `pypdf` | Kept as a fallback; used internally by some langchain-community loaders. |
| `cryptography` | Required by pypdf to open AES-encrypted PDFs. |
| `python-docx` | Replaces `docx2txt` for DOCX files. Extracts what docx2txt silently dropped: **floating text boxes**, **footnotes**, **table structure** (pipe-separated columns with merged-cell deduplication), and section headers/footers. |

**What each loader extracts vs. what it skips:**

| Content | `PyMuPDFLoader` (PDF) | `PythonDocxLoader` (DOCX) |
|---|---|---|
| Body text | ✅ | ✅ |
| Tables | ✅ structure preserved | ✅ pipe-separated rows, merged cells deduplicated |
| Multi-column layout | ✅ correct reading order | n/a |
| Text boxes / floating frames | ❌ needs OCR | ✅ tagged `[Text Box]` |
| Headers / footers | ⚠️ inconsistent | ✅ tagged `[Header]` / `[Footer]` |
| Footnotes | ❌ | ✅ tagged `[Footnote]` |
| Text in images / scans | ❌ needs Tesseract OCR | ❌ needs Tesseract OCR |
| SmartArt / embedded objects | ❌ | ❌ |
| Form field values | ❌ | n/a |

**Remaining gap — OCR:** Text embedded in images (scanned pages, diagram labels, charts) requires Tesseract OCR. The strategy when implemented: extract with MuPDF; if a page yields < ~50 characters it's likely image-only, then OCR that page. Not yet implemented.

### Web UI

| Library | Why It's Here |
|---|---|
| `gradio >=5.0` | Browser-based chat UI with sources table, diagnostic panels, and token-by-token streaming. **Must be 5.x** — Gradio 4 pins an old `huggingface_hub` version that conflicts with `sentence-transformers 5.x`. |

### Guardrails (Phase 4)

| Library | Why It's Here |
|---|---|
| `presidio-analyzer` | Microsoft's PII detection engine. Identifies emails, SSNs, phone numbers, credit card numbers, etc. in query text using spacy NLP models. Runs locally — no data sent anywhere. |
| `presidio-anonymizer` | Companion to presidio-analyzer. Replaces detected PII with type tags like `<EMAIL_ADDRESS>` or `<US_SSN>`. |
| `spacy` | NLP framework that presidio-analyzer uses under the hood for named-entity recognition. Requires a language model download (see installation). |

**After installing**, download the spacy English model (one-time):
```powershell
python -m spacy download en_core_web_sm
```
`en_core_web_sm` (~12 MB) is used instead of `en_core_web_lg` (~560 MB) to preserve RAM on the 12 GB laptop. Accuracy is slightly lower but sufficient for redacting common PII types.

### Fine-Tuning (Phase 5)

| Library | Why It's Here |
|---|---|
| `unsloth` | QLoRA training framework optimized for CPU + low RAM. Wraps HuggingFace model loading with 4-bit quantization to fit 9B parameters into 12 GB RAM. |
| `trl` | HuggingFace's `SFTTrainer` — supervised fine-tuning loop used by Unsloth. |
| `datasets` | HuggingFace `Dataset` class — wraps training prompts for the SFTTrainer. |
| `transformers` | HuggingFace model hub for base model loading (merge step) and `TrainingArguments`. |
| `accelerate` | HuggingFace training backend; required by trl/SFTTrainer even on CPU. |
| `bitsandbytes` | 4-bit weight quantization for loading Qwen 9B within RAM. Windows install: `pip install bitsandbytes --prefer-binary`. |
| `peft` | LoRA adapter layer injection and merging (used in merge_and_export.py). |

**Install order matters on CPU-only machines:**
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install unsloth trl datasets transformers accelerate peft
pip install bitsandbytes --prefer-binary
```

### Testing

| Library | Why It's Here |
|---|---|
| `pytest` | Test framework. All heavy models are mocked — 186 tests run in ~22 seconds. |

---

## 5. Auto-Downloaded Models (No Manual Action)

These download automatically on first use via the HuggingFace cache
(`C:\Users\YOUR_USERNAME\.cache\huggingface\hub\`):

| Model | Size | Used For | When Downloaded |
|---|---|---|---|
| `BAAI/bge-small-en-v1.5` | ~22 MB | Converting text → 384-dim vectors for ChromaDB | First `python ingest.py` |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | ~90 MB | Reranker: scores (query, chunk) pairs together | First `python rag_query.py` or `python app.py` |

**Why these models?**
- `BAAI/bge-small-en-v1.5` — slightly larger than the older MiniLM but meaningfully more accurate
  at semantic similarity. Better retrieval quality directly improves the topic relevance guardrail
  and the reranker's candidate pool. Note: specify the full `BAAI/` prefix in config — without it
  HuggingFace looks in the wrong namespace and returns 401 Unauthorized.
- `cross-encoder/ms-marco-MiniLM-L-6-v2` — trained on Microsoft's MARCO passage ranking
  dataset (real web search queries). Reads query + chunk *together* in one pass, producing a
  precise relevance score (vs. vector search which scores them separately). ~5ms per pair on CPU.

---

## 6. Key Design Decisions

| Decision | Why |
|---|---|
| **Three models in one project** | Different speed/quality tradeoffs. Nemotron for daily use, Qwen when accuracy matters. A/B comparison shows you the difference concretely. |
| **ChromaDB, not FAISS/Pinecone** | Embedded (no server), persists to disk as plain files, pure Python install — works fully offline on any laptop. |
| **Two-stage retrieval: top_k=15 → reranker → top_n=5** | Vector search is fast but approximate — scores query and chunk *separately*. The cross-encoder sees them *together*, giving much higher precision. Cast a wide net, then be selective. |
| **chunk_size=1000, overlap=150** | Was 500/50 — the LLM was only receiving ~300 of 3,300 available context tokens (9%). At 1000 chars, 5 chunks pass ~1,250 tokens — a 4× increase in usable context with no hardware change. Overlap scales with chunk size (15%) so boundary sentences appear in both adjacent chunks. |
| **Partial GPU offload (8–10 layers)** | UMA iGPU shares system RAM. 0 layers wastes Vulkan; 99 layers causes OOM. Partial offload accelerates prompt prefill without exhausting RAM. |
| **`pipeline.py` as a shared layer** | CLI (`rag_query.py`) and web UI (`app.py`) need identical logic. One place to maintain means Phase 3 observability hooks get added once and work in both. |
| **`query_pipeline_stream()` for the UI** | Streaming yields tokens as generated so the answer box fills in real time. Without it the user waits 30–120 seconds in silence then sees the full answer at once. |
| **Gradio 5.x** | `sentence-transformers 5.x` requires `huggingface_hub>=1.0`. Gradio 4 pinned an incompatible older version — direct conflict. Gradio 5 removed the pin. |
| **Answer box is `gr.Markdown`** | Renders bold, headers, bullet lists, and code blocks from the LLM's answer. A plain `gr.Textbox` shows raw markdown syntax instead. |
| **Path context enrichment on every chunk** | Organisational hierarchy (e.g. `Acme › ProjectAlpha`) is prepended to each chunk's text *after* splitting, so every chunk's embedding includes the folder context — not just the first chunk of each page. |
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

# 5. Download the spacy language model used by the PII guardrail (one-time, ~12 MB)
python -m spacy download en_core_web_sm

# 6. Add your documents
#    Edit WATCH_DIRS in config.py to point to your document folders, OR
#    drop files directly into docs/

# 7. Build the vector database (run once; re-run when you add new docs)
python ingest.py

# 8. Verify everything works
pytest tests/ -v          # 171 tests should pass

# 9. Use it
python rag_query.py       # terminal chat
python app.py             # browser UI at http://127.0.0.1:7860
```

---

## 8. Daily Use

```powershell
# Activate environment first
.venv\Scripts\Activate.ps1

# Web UI (recommended — streaming answer, all diagnostic panels)
python app.py

# CLI — default model (set by ACTIVE_MODEL in config.py)
python rag_query.py

# CLI — specific model
python rag_query.py --model nemotron
python rag_query.py --model qwen
python rag_query.py --model gemma

# View query history (Phase 3 — Observability)
python rag_query.py --traces         # last 10 queries
python rag_query.py --traces --n 25  # last 25 queries

# Add new documents then re-index (only new files are processed)
python ingest.py

# Run tests
pytest tests/ -v
pytest tests/ -x          # stop on first failure
```

---

## 9. Observability — Query Trace Log (Phase 3)

Every query is automatically recorded to `obs_traces.db` (SQLite, auto-created, gitignored).
This lets you debug bad answers retrospectively — the same pattern as LangSmith or Arize
in production, but fully offline using Python's built-in `sqlite3`.

**What gets logged per query:**

| Column | Contents |
|---|---|
| `timestamp` | When the query ran (ISO format) |
| `model` | Which model answered (`nemotron`, `gemma`, `qwen`) |
| `query` | The question asked (after PII redaction if applicable) |
| `top_chunk` | Text of the highest-ranked retrieved chunk |
| `top_score` | Reranker score of that chunk (NULL when reranker off) |
| `num_chunks` | How many chunks were passed to the LLM |
| `prompt` | Full formatted prompt sent to the LLM (NULL if `log_prompt=False`) |
| `answer` | LLM's generated answer |
| `latency_ms` | Total pipeline time in milliseconds |

**Config flags** in `OBSERVABILITY_CONFIG`:
- `enabled: False` — disables all logging
- `log_prompt: False` — skips storing the full prompt (saves disk space)

**View traces in the CLI:**
```powershell
python rag_query.py --traces        # last 10
python rag_query.py --traces --n 50 # last 50
```

**Query the raw database directly** (standard SQL):
```powershell
python -c "
import sqlite3
conn = sqlite3.connect('./obs_traces.db')
for row in conn.execute('SELECT id, model, latency_ms, answer FROM traces ORDER BY id DESC LIMIT 5'):
    print(row)
"
```

**Blocked queries are never logged.** If the topic guardrail blocks a question, nothing is
written to `obs_traces.db` — only queries that reached the LLM appear in the log.

---

## 10. Guardrails — Safety Checks (Phase 4)

Three lightweight checks run on every query. None require an additional LLM — they reuse
components already in memory.

### Layer 1 — PII Detection (input, before retrieval)

Scans the query for personally identifiable information: email addresses, SSNs, phone numbers,
credit card numbers, etc. using Microsoft's Presidio library (local, offline).

**What it does:** redacts PII and continues — it does NOT block the query.

```
You: My SSN is 123-45-6789, what does my resume say about leadership?
[Guardrail] PII detected and redacted from query
→ Pipeline receives: "My SSN is <US_SSN>, what does my resume say about leadership?"
```

PII is replaced with type tags like `<EMAIL_ADDRESS>`, `<US_SSN>`, `<PHONE_NUMBER>`.
The redacted query (not the original) is what gets stored in `obs_traces.db`.

**Config:** `pii_detection: False` to disable.

### Layer 2 — Topic Relevance (input, before retrieval)

Embeds the query and compares it to your indexed documents using cosine similarity.
If the question is completely unrelated to your document collection, there's nothing
useful to retrieve — this layer blocks the query rather than letting the LLM hallucinate.

```
You: What is the weather in Dallas this weekend?
[Guardrail] Blocked: off-topic
```

Uses the already-loaded `HuggingFaceEmbeddings` instance — **zero extra RAM**.

**Config:**
- `topic_relevance: False` to disable
- `topic_threshold: 0.40` — queries scoring below this are blocked.
  Raise toward 0.5 for stricter filtering; lower toward 0.1 to allow more through.
  Note: set to 0.25 originally but raised to 0.40 after weather queries slipped through
  because the indexed documents happened to contain weather-related content.

### Layer 3 — Confidence Threshold (output, after generation)

Checks the reranker's top score after the answer is generated. A low score means the best
retrieved chunk was not very relevant — the LLM may be extrapolating or hallucinating.
This layer warns rather than blocks, so you still see the answer.

```
Assistant: Based on the documents, ...
⚠  Low confidence — answer may not be grounded in your documents.
```

Skipped when the reranker is disabled (no score to compare against).

**Config:**
- `confidence_threshold: 0.50` — scores below this trigger the warning.
  Raise to catch more borderline answers; lower to reduce false warnings.

### Ingest-time PII scrubbing (optional)

`scrub_pii_at_ingest: False` by default. Set to `True` only when indexing documents that
genuinely contain sensitive PII — personal tax returns, HR records, medical notes.
**Do NOT enable for published books or general documents** — presidio flags names, place
names, and biographical details as PII, corrupting the very content you want to search.
Requires a full re-ingest (delete `chroma_db/` then run `ingest.py`) to take effect.

### en_core_web_sm vs. en_core_web_lg

Presidio is explicitly configured to use `en_core_web_sm` (~12 MB). Without this explicit
configuration it will auto-download `en_core_web_lg` (~400 MB) at first use. The small model
is sufficient for detecting common PII types (SSN, email, phone, credit card).

### Disabling guardrails entirely

Set `GUARDRAILS_CONFIG["enabled"] = False` in `config.py` to bypass all three layers
with zero overhead. Useful for A/B comparison or when guardrails are too aggressive.

---

## 11. Path Context Enrichment

Every chunk stored in ChromaDB includes a plain-text context header prepended to the content:

```
[Context: Acme › ProjectAlpha | Document: report.pdf | Page: 2]

...actual chunk text...
```

**Why this matters:** Vector search embeds the query and each chunk independently, then
compares them. Without the header, a query like *"what does the Acme report say about
Q3 results?"* must match purely on the word "Q3" — the folder hierarchy is invisible.
With the header, the embedding captures both the content *and* the organisational context,
so queries that reference a client, project, or folder naturally match the right documents.

The header is added **after** splitting (not before), so every chunk gets it — not just the
first chunk of each page.

**Sources display** in both the CLI and the Gradio UI shows the breadcrumb instead of the
raw full file path:
```
1. Acme › ProjectAlpha › report.pdf (page 2)  score: 8.43
```

**WATCH_DIRS structure** — the breadcrumb is derived from the folder path relative to the
nearest `WATCH_DIRS` root. A file at:
```
C:\Users\YOUR_USERNAME\Documents\Business\Acme\ProjectAlpha\report.pdf
                                          ^--- WATCH_DIR root
```
produces breadcrumb: `Acme › ProjectAlpha`

Files placed directly in the watch root (no sub-folder) show only the filename with no breadcrumb.

**Re-ingest required** after adding this feature or after changing `WATCH_DIRS` structure.

---

## 12. ChromaDB — What It Stores and Why

For each chunk of text, ChromaDB stores:
- **Embedding vector** — a list of 384 numbers encoding the chunk's meaning (~1.5 KB)
- **Chunk text** — the passage prefixed with `[Context: Folder › Sub | Document: file.pdf | Page: N]`
- **Metadata** — `source` (full path), `page`, `path_context` (breadcrumb string), `folder_parts` (list)
- **Chunk ID** — a hash so re-ingestion skips already-indexed files

The chunk text is technically a duplicate of your source files, but it is required — at query
time, ChromaDB returns the actual text passages to the LLM. The embedding alone cannot be
converted back to text. Total overhead is ~2 KB per chunk; embeddings account for ~75% of that.

**Never delete `chroma_db/`.** Rebuilding it means re-ingesting all documents from scratch.
If you change the embedding model you *must* delete and rebuild — different models produce
incompatible vector spaces.

---

## 13. GPU Layer Settings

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

## 14. Troubleshooting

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

### "Everything gets blocked as off-topic"
The `topic_threshold` in `GUARDRAILS_CONFIG` may be too high for your document collection,
or your ChromaDB index may be empty. Check: `python rag_query.py --traces` — if no traces
exist, run `python ingest.py` first. If docs are indexed, lower `topic_threshold` to `0.10`.

### "PII redaction is removing things it shouldn't"
Presidio uses en_core_web_sm which is less accurate than the large model. False positives
(over-redaction) are rare but possible. Set `pii_detection: False` in `GUARDRAILS_CONFIG`
to disable that layer, or switch to `en_core_web_lg` for better accuracy at the cost of
~560 MB RAM.

### "obs_traces.db keeps growing"
The file accumulates all query history indefinitely. To reset it:
```powershell
Remove-Item obs_traces.db   # deletes the file; it will be auto-recreated on next query
```

### Adding new documents
Drop files into any `WATCH_DIRS` folder and re-run `python ingest.py`.
Only new files are processed — existing vectors are preserved.

---

## 15. What "Fully Offline" Means

After initial setup, this system makes **zero network calls** during operation:

- LLM: runs locally via `llama-cpp-python` — no API key, no OpenAI, no Anthropic
- Embeddings: cached locally in `C:\Users\YOUR_USERNAME\.cache\huggingface\hub\`
- Reranker: same HuggingFace local cache
- ChromaDB: local SQLite + binary files in `./chroma_db/`
- Gradio UI: serves at `127.0.0.1:7860` — not accessible from other machines

Your documents never leave your machine.

---

## 16. Phase Roadmap

| Phase | Status | What It Adds |
|---|---|---|
| Phase 1 — Baseline RAG | ✅ Complete | ingest, embed, retrieve, generate |
| Phase 2 — Reranking | ✅ Complete | cross-encoder scores all top_k; keeps top_n for LLM |
| Gradio UI | ✅ Complete | streaming answer, sources table, diagnostic panels |
| Phase 3 — Observability | ✅ Complete | SQLite trace log (`obs_traces.db`), `--traces` CLI flag |
| Phase 4 — Guardrails | ✅ Complete | PII redaction (presidio), topic relevance check, confidence threshold |
| Path Context Enrichment | ✅ Complete | folder breadcrumb in every chunk embedding + sources display |
| Loader Upgrade | ✅ Complete | PyMuPDF (PDF tables/columns) + python-docx (text boxes, footnotes, table structure) |
| Context Budget Fix | ✅ Complete | chunk 500→1000, overlap 50→150, top_k 10→15, top_n 3→5 — 4× more context to LLM |
| Phase 5 — Fine-Tuning | 🔄 In progress | QLoRA fine-tuning on 51 Q&A pairs; `finetune.py` + `merge_and_export.py` built; training pending |

**186 tests green.**

---

## 16b. Phase 5 — Fine-Tuning (QLoRA via Unsloth)

RAG grounds answers in documents. Fine-tuning shapes **how** the model answers — citation style, response structure, and refusal behavior. Together they produce a model that retrieves facts accurately (RAG) and presents them consistently in your preferred format (fine-tuning).

### Training data
`training_data.json` — 51 Alpaca-format Q&A samples covering:
- Professional document Q&A (structured citation style)
- Yoga domain answers (header/bullet formatting)
- Guardrail edge cases (graceful out-of-scope responses)

### Run fine-tuning
```bash
# Activate your Python environment first
python finetune.py --epochs 1    # quick validation (1 epoch, ~40 min on i7)
python finetune.py               # full run (3 epochs, ~2–4 hours on i7)
# Output: ./finetuned_adapter/
```

**Before training — RAM prep:** Close ALL other applications. Qwen 9B + QLoRA needs ~9–10 GB.
If OOM occurs, switch to Gemma: `python finetune.py --model gemma`

### Key training config (FINETUNE_CONFIG in finetune.py)
| Setting | Value | Why |
|---|---|---|
| `r` (LoRA rank) | 8 | safe for 12 GB shared RAM; lower = less memory |
| `batch_size` | 1 | must be 1 on UMA iGPU |
| `grad_accum` | 8 | effective batch size = 8 |
| `max_seq_length` | 1024 | covers 95% of samples; keeps RAM low |
| `gradient_checkpointing` | True | required to fit in 12 GB |
| `epochs` | 3 | balances quality vs. overfitting on 51 samples |

### Export to GGUF
Before running, update `MERGE_CONFIG["convert_script"]` in `merge_and_export.py` to the
absolute path of `convert_hf_to_gguf.py` inside your local llama.cpp clone.
```bash
python merge_and_export.py
# Output: ./models_finetuned/qwen3.5-9b-rag-finetuned-Q4_K_M.gguf
```

### Wire into RAG pipeline (after GGUF confirmed)
Add to `config.py` — **only after** the GGUF exists at the path above:
```python
# AVAILABLE_MODELS
"qwen_finetuned": os.path.join("./models_finetuned", "qwen3.5-9b-rag-finetuned-Q4_K_M.gguf"),

# GPU_LAYERS_PER_MODEL
"qwen_finetuned": 8,
```

### A/B evaluation questions
```bash
python rag_query.py --model qwen            # baseline
python rag_query.py --model qwen_finetuned  # fine-tuned
```
Test questions:
1. "What training certifications have I completed?"
2. "What was the project status in Q1 2024?"
3. "What is the weather in Dallas?" — should trigger guardrail
4. "Give me all details on the contract offer" — structured legal summarization
5. "Briefly explain Ashtanga Yoga" — yoga domain structure

---

## 17. Production Upgrade Roadmap

What would change if this were a production RAG system — and what is achievable on this hardware.

### Context Budget (current vs. production)

```
                      Current         Production
chunk_size            1,000 chars     256–512 tokens (semantic boundaries)
top_k                 15              50–100
top_n                 5               8–12
context to LLM        ~1,250 tokens   8,000–20,000 tokens
n_ctx                 4,096           32K–128K
max_tokens            512             1,024–2,048
```

The `n_ctx` ceiling is the biggest single gap and is **hardware-bound** — you cannot push past ~4,096 at 12 GB RAM with a 5 GB model loaded without OOM.

---

### Upgrade Priority List (feasible on this laptop, roughly ordered)

#### 1. `bge-large` Embedding Model ← do this first
- Change `EMBED_MODEL` in `config.py` to `"BAAI/bge-large-en-v1.5"`
- Size: ~130 MB (vs ~22 MB for bge-small). Dimensions: 768 (vs 384).
- MTEB score: ~65–68 (vs ~62). Better at separating semantically close but distinct concepts.
- **Requires full re-ingest** — incompatible vector space.
- Cost: ~3× slower ingest. Query latency unaffected (embedding is fast).

#### 2. Parent-Child Chunking ← highest quality gain
- Index small chunks (300–400 chars) for retrieval precision.
- Store a `parent_id` in each chunk's metadata pointing to a larger parent (1,500–2,000 chars).
- When a small chunk is retrieved, look up and pass its full parent to the LLM.
- **Result:** precise retrieval + rich context — you get both simultaneously.
- **Implementation:** refactor `ingest.py` (two-pass chunking + parent_id metadata) and `pipeline.py` (parent lookup on retrieval hit).
- No re-indexing of the parent text itself — only the small child chunks are embedded.

#### 3. `ms-marco-MiniLM-L-12` Reranker ← one line
- Change `RERANKER_CONFIG["model"]` to `"cross-encoder/ms-marco-MiniLM-L-12-v2"`
- Size: ~180 MB (vs ~90 MB for L-6). 2× more accurate.
- Drop-in replacement — no code changes. Slightly slower per pair but still CPU-fast.
- **No re-ingest required.**

#### 4. Hybrid Search (BM25 + Vector Fusion) ← second-highest quality gain
- BM25 (keyword search) catches exact matches that dense vectors miss: names, IDs, codes, acronyms.
- Fuse BM25 and vector scores using Reciprocal Rank Fusion (RRF) before reranking.
- Library: `rank_bm25`. Build a BM25 index from the same chunks at ingest time; query both at runtime and merge.
- ChromaDB does not support BM25 natively — maintain a parallel in-memory or on-disk BM25 index.
- **Implementation:** add BM25 index build in `ingest.py`, fuse scores in `pipeline.py`.

#### 5. MMR Deduplication ← 30-minute change
- Maximal Marginal Relevance prevents 5 near-identical chunks crowding out diverse coverage.
- ChromaDB supports it natively: pass `search_type="mmr"` to the retriever.
- Particularly useful when many chunks come from the same dense document (e.g., a long PDF).

#### 6. Faithfulness Scoring (output guardrail) ← most important missing guardrail
- Current confidence check only looks at the reranker score — it doesn't verify the answer.
- Faithfulness scoring uses an NLI (Natural Language Inference) model to check: *is the LLM's answer actually entailed by the retrieved chunks, or did it hallucinate?*
- Library: `sentence-transformers` (already installed) with a cross-encoder NLI model.
- Warn or flag when the answer contradicts or is unsupported by the retrieved text.
- This is what RAGAS and TruLens do in production — we'd build a lightweight local version.

---

### What Requires Better Hardware

| Upgrade | Blocker |
|---|---|
| n_ctx > 4,096 | OOM at 12 GB RAM with a 5 GB model loaded |
| Large faithfulness / NLI models | Too RAM-heavy alongside LLM + ChromaDB + embeddings |
| Sub-second query latency | CPU-bound token generation; needs dedicated GPU |
| Dedicated VRAM offload | UMA iGPU shares system RAM — no true VRAM pool |
| Production vector DB (Pinecone, Qdrant, Weaviate) | Require a server; ChromaDB is the right local choice |

---

### Production Settings Reference Table

| Layer | Current | Production Target |
|---|---|---|
| **Chunking strategy** | Fixed character split | Semantic chunker (split at meaning boundaries) |
| **Index chunk size** | 1,000 chars | 256–512 tokens (small, for retrieval precision) |
| **Context chunk size** | same | 1,500–2,000 tokens (parent chunk passed to LLM) |
| **Embedding model** | `bge-small` (384-dim, ~62 MTEB) | `bge-large` (768-dim, ~66 MTEB) |
| **Search type** | Dense vector only | Hybrid = dense + BM25, fused with RRF |
| **top_k** | 15 | 50–100 |
| **Reranker** | `ms-marco-MiniLM-L-6-v2` | `ms-marco-MiniLM-L-12-v2` |
| **top_n** | 5 | 8–12 with MMR deduplication |
| **Context to LLM** | ~1,250 tokens | 8,000–20,000 tokens |
| **n_ctx** | 4,096 | 32K–128K |
| **Confidence check** | Reranker score threshold | Faithfulness scoring (NLI entailment check) |
| **Hallucination eval** | None | RAGAS / TruLens automated pipeline |
| **Query routing** | None | Route by query type (lookup / comparison / summary) |

---

*Built for: Intel i7 · 12 GB RAM · Intel Iris Plus (Vulkan) · Windows 11 · llama.cpp*
