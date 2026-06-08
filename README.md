# Local RAG

A fully offline Retrieval-Augmented Generation (RAG) system built for a resource-constrained Windows laptop. No cloud APIs. No data egress. Everything runs on-device.

**Stack:** Python · llama-cpp-python (Vulkan) · ChromaDB · sentence-transformers · LangChain · Gradio  
**Hardware target:** Intel i7 · 12 GB RAM · Intel Iris Plus iGPU · Windows 11

---

## What It Does

Instead of asking an LLM to answer from memory (which causes hallucinations), this system first retrieves the most relevant passages from your own documents, then hands that text to the model as grounded context.

```
Your Documents  →  ingest.py  →  ChromaDB (vector DB on disk)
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

---

## Features

| Phase | Feature | Status |
|---|---|---|
| 1 | Baseline RAG — ingest, embed, retrieve, generate | ✅ Complete |
| 2 | Cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`) | ✅ Complete |
| 2.5 | Gradio web UI — streaming answer, sources table, diagnostic panels | ✅ Complete |
| 3 | Observability — SQLite trace log, `--traces` CLI flag | ✅ Complete |
| 4 | Guardrails — PII redaction (Presidio), topic relevance, confidence threshold | ✅ Complete |
| — | Path context enrichment — folder breadcrumb in every chunk embedding | ✅ Complete |
| — | Loader upgrade — PyMuPDF (tables/columns) + python-docx (text boxes, footnotes) | ✅ Complete |
| 5 | QLoRA fine-tuning pipeline (`finetune.py` + `merge_and_export.py`) | 🔄 Proof-of-concept |

**186 automated tests. All green.**

---

## Architecture

```
rag_query.py  (CLI, ~50 lines)  ─┐
                                  ├─→ pipeline.py  (load_models · query_pipeline · build_prompt)
app.py        (Gradio UI)       ─┘        ↓
                                 reranker.py · observability.py · guardrails.py
```

`pipeline.py` is the shared logic layer. Both the CLI and the web UI call the same functions — retrieval, reranking, prompting, generation, and trace logging happen once and work everywhere.

---

## Models Supported

All models are GGUF Q4\_K\_M, managed locally via [LM Studio](https://lmstudio.ai).

| Key | Model | Size | Best For |
|---|---|---|---|
| `nemotron` | NVIDIA Nemotron-3-Nano-4B | 2.64 GB | Default — fastest, lowest RAM |
| `gemma` | Gemma-4-E4B (MoE) | 4.97 GB | Strong instruction following |
| `qwen` | Qwen3.5-9B | 5.24 GB | Best answer quality |

GPU acceleration uses Vulkan partial layer offload via `llama-cpp-python` compiled with `-DGGML_VULKAN=ON`. On a UMA iGPU (shared system RAM), partial offload (8–10 layers) accelerates prompt prefill without exhausting memory.

---

## Quick Start

### Prerequisites

- [Visual Studio Build Tools 2022](https://visualstudio.microsoft.com/downloads/) — Desktop C++ workload (includes CMake)
- [Vulkan SDK](https://vulkan.lunarg.com/sdk/home)
- [LM Studio](https://lmstudio.ai) — download at least one model (Nemotron recommended to start)
- Python 3.11+

### Install

```powershell
# 1. Clone and create a virtual environment
git clone https://github.com/proplanx-Venkata/local-rag.git
cd local-rag
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Build llama-cpp-python with Vulkan support (~5 min compile)
$env:CMAKE_ARGS="-DGGML_VULKAN=on"
pip install llama-cpp-python --upgrade --force-reinstall --no-cache-dir

# 4. Download the spacy model used by the PII guardrail
python -m spacy download en_core_web_sm
```

### Configure

Edit `config.py` — two things to set:

```python
# 1. Point to your LM Studio models folder
_LMS = r"C:\Users\YOUR_USERNAME\.lmstudio\models\lmstudio-community"

# 2. Add the folders you want to index
WATCH_DIRS = [
    r"C:\path\to\your\documents",
]
```

### Run

```powershell
# Index your documents (run once; re-run after adding new files)
python ingest.py

# Verify setup
pytest tests/ -v

# Web UI (recommended)
python app.py
# Open http://127.0.0.1:7860

# CLI
python rag_query.py
python rag_query.py --model qwen
python rag_query.py --traces        # show last 10 logged queries
```

---

## Web UI

Five panels on every query:

| Panel | Contents |
|---|---|
| **Answer** | LLM response rendered as Markdown |
| **Narration** | Plain-English summary — chunks retrieved, reranked, guardrail status, latency |
| **Sources** | All top-k chunks with rank, breadcrumb, score, and Kept ✓/✗ after reranking |
| **Context** | Full text of chunks passed to the LLM |
| **Diagnostic** | Per-stage timings, token budget, model config, full prompt |

---

## Guardrails

Three lightweight safety layers — no additional LLM required:

1. **PII redaction** (input) — Presidio detects and redacts emails, SSNs, phone numbers before retrieval. Redacted query is logged; original is not.
2. **Topic relevance** (input) — embeds the query and compares to indexed documents. Blocks off-topic questions rather than letting the LLM hallucinate an answer.
3. **Confidence threshold** (output) — warns when the reranker's top score is low, signalling the answer may not be grounded in your documents.

---

## Observability

Every query is logged to `obs_traces.db` (SQLite, local, gitignored):

```
timestamp · model · query · top_chunk · top_score · num_chunks · prompt · answer · latency_ms
```

```powershell
python rag_query.py --traces        # last 10
python rag_query.py --traces --n 50 # last 50
```

Same pattern as LangSmith / Arize — fully offline using Python's built-in `sqlite3`.

---

## Path Context Enrichment

Every chunk stored in ChromaDB is prefixed with its organisational context:

```
[Context: Acme › ProjectAlpha | Document: report.pdf | Page: 2]

...actual chunk text...
```

This means a query like *"what does the Acme report say about Q3?"* matches on both content and folder hierarchy — not just keyword overlap. The prefix is added **after** splitting so every chunk gets it.

Sources display as a breadcrumb in both CLI and UI:
```
1. Acme › ProjectAlpha › report.pdf (page 2)   score: 8.43
```

---

## Fine-Tuning (Phase 5)

`finetune.py` runs QLoRA fine-tuning via HuggingFace `transformers` + `peft` + `SFTTrainer`. Tested on CPU with Qwen 2.5-0.5B-Instruct (1 epoch, no OOM). Full Qwen 9B fine-tune requires a GPU environment.

```powershell
python finetune.py --epochs 1    # quick validation
python finetune.py               # full 3-epoch run
python merge_and_export.py       # merge adapter → export GGUF
python rag_query.py --model qwen_finetuned
```

Key config (fits in 12 GB shared RAM): `r=8`, `batch_size=1`, `grad_accum=8`, `max_seq_length=1024`, `gradient_checkpointing=False` (CPU — checkpointing made training ~2 hrs/step).

---

## Key Design Decisions

| Decision | Why |
|---|---|
| **ChromaDB, not FAISS/Pinecone** | Embedded, persists to disk as plain files, pure Python install — works fully offline |
| **Two-stage retrieval: top\_k=15 → reranker → top\_n=5** | Vector search scores query and chunk separately (approximate). Cross-encoder sees them together (precise). Cast wide, then filter. |
| **chunk\_size=1000, overlap=150** | At 500 chars the LLM received only ~300 of 3,300 available context tokens (9%). At 1000 chars, 5 chunks pass ~1,250 tokens — 4× more usable context with no hardware change. |
| **Partial GPU offload (8–10 layers)** | UMA iGPU shares system RAM. 0 layers wastes Vulkan; 99 layers causes OOM. Partial offload accelerates prompt prefill without exhausting RAM. |
| **`pipeline.py` as shared layer** | CLI and web UI need identical logic. One place to maintain means Phase 3 observability hooks get added once and work in both. |

---

## Production Upgrade Path

What would change moving to a production deployment — all feasible on better hardware:

1. **`bge-large` embeddings** — 768-dim vs 384-dim; ~65 MTEB vs ~62. Drop-in replacement, requires re-ingest.
2. **Parent-child chunking** — index small chunks (300 chars) for precision; retrieve and pass their full parent (1,500 chars) to the LLM.
3. **`ms-marco-MiniLM-L-12` reranker** — 2× more accurate than L-6, one config line change.
4. **Hybrid search (BM25 + vector + RRF)** — catches exact matches (names, IDs, codes) that dense vectors miss.
5. **MMR deduplication** — prevents near-identical chunks crowding out diverse coverage.
6. **Faithfulness scoring** — NLI entailment check to catch hallucinations the confidence threshold misses.

---

## File Reference

| File | Purpose |
|---|---|
| `config.py` | Single source of truth — all settings, model paths, thresholds |
| `ingest.py` | Load → split → enrich → embed → store in ChromaDB |
| `pipeline.py` | Shared logic: `load_models`, `query_pipeline`, `build_prompt` |
| `reranker.py` | Cross-encoder reranking |
| `observability.py` | SQLite trace logging |
| `guardrails.py` | PII redaction + topic check + confidence threshold |
| `rag_query.py` | CLI entry point (~50 lines) |
| `app.py` | Gradio web UI |
| `finetune.py` | QLoRA fine-tuning |
| `merge_and_export.py` | Merge LoRA adapter + export to GGUF |
| `LOCAL_RAG_GUIDE.md` | Full human-readable reference — install, config, troubleshooting |

---

*Built on: Intel i7 · 12 GB RAM · Intel Iris Plus (Vulkan) · Windows 11*

---

**Author:** [Ved Venkata](https://www.linkedin.com/in/vedananda/) — Sr. Technical Program Manager | AI/ML · SAFe RTE · $20M+ Programs | Fortune 100 Delivery
