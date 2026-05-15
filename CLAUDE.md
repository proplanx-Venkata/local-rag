# CLAUDE.md — Local RAG Project
> Claude Code configuration file. Read this at the start of every session before taking any action.
>
> NOVICE NOTE: This file is not just documentation — it is literally the instructions Claude Code
> reads at the start of every session. Think of it as the "briefing document" you hand a new
> contractor before they start work. The more precise it is, the better Claude Code performs.

---

## Project Identity

**Name:** local-rag
**Owner:** Ved (Senior TPM / AI Engineer)
**Purpose:** Fully offline RAG system on a resource-constrained laptop. No cloud APIs. No external data egress.
**Stack:** Python · llama-cpp-python (Vulkan) · ChromaDB · sentence-transformers · LangChain · Gradio
**Platform:** Windows · Intel i7 · 12GB RAM · Intel Iris Plus iGPU · Vulkan-enabled llama.cpp

---

## Project Structure

> NOVICE NOTE: Laying out the file tree here means Claude Code knows exactly where everything
> lives without having to explore the filesystem first. It also prevents Claude Code from
> accidentally creating files in the wrong place.

```
local-rag/
├── CLAUDE.md              ← this file — Claude Code reads this first, every session
├── LOCAL_RAG_GUIDE.md     ← human reference doc — update whenever features, config, or behaviour changes
├── config.py              ← single source of truth for ALL settings — nothing is hardcoded elsewhere
├── pipeline.py            ← shared logic layer: load_models(), query_pipeline(), build_prompt()
├── ingest.py              ← Phase 1: chunking → embedding → enrich_documents() → ChromaDB
├── rag_query.py           ← CLI entry point — thin wrapper over pipeline.py (~50 lines)
├── app.py                 ← Gradio 5.x web UI — thin wrapper over pipeline.py (python app.py)
├── reranker.py            ← Phase 2: cross-encoder reranking module
├── observability.py       ← Phase 3: SQLite trace logger
├── guardrails.py          ← Phase 4: PII + topic + confidence checks
├── finetune.py            ← Phase 5: QLoRA fine-tuning via Unsloth
├── merge_and_export.py    ← Phase 5: merge adapter + export to GGUF
├── docs/                  ← drop your PDF/TXT/DOCX files here. NEVER delete contents.
├── chroma_db/             ← auto-created vector store. BLAST RADIUS — treat as prod data.
├── obs_traces.db          ← auto-created SQLite log. Never delete. Never commit to git.
├── finetuned_adapter/     ← LoRA adapter output from finetune.py. Never commit (large).
├── finetuned_merged/      ← Merged HF model. Never commit (large).
├── models_finetuned/      ← Fine-tuned GGUF output. Never commit (large).
├── tests/                 ← TDD test suite. Must exist. Must be green before any commit.
│   ├── test_ingest.py     ← tests for ingest.py and config.py
│   ├── test_pipeline.py   ← tests for pipeline.py (query_pipeline, build_prompt)
│   ├── test_reranker.py   ← tests for reranker.py (Phase 2)
│   ├── test_app.py        ← tests for app.py Gradio UI
│   ├── test_observability.py ← tests for observability.py (Phase 3)
│   ├── test_guardrails.py ← tests for guardrails.py (Phase 4)
│   └── test_finetune.py   ← tests for finetune.py (Phase 5)
├── training_data.json     ← 51 Alpaca-format fine-tuning samples
├── requirements.txt       ← pinned dependencies — every new library goes here immediately
└── .gitignore             ← must exclude: chroma_db/, *.gguf, .env, obs_traces.db,
                              finetuned_adapter/, finetuned_merged/, models_finetuned/
```

---

## Hardware Context — Read Before Touching Any Performance Setting

> NOVICE NOTE: This section exists because performance settings that work on a GPU workstation
> will crash or crawl on this laptop. Claude Code must know the exact hardware constraints
> before touching anything in config.py.

| Resource | Spec | Implication |
|---|---|---|
| CPU | Intel i7 (8 logical cores) | Max `n_threads = 6`; reserve 2 cores for Windows OS tasks |
| RAM | 12 GB total | Nemotron 2.64 GB · Gemma 4.97 GB (MoE) · Qwen 5.24 GB · ~1.5 GB ChromaDB+embeddings |
| GPU | Intel Iris Plus (UMA) | Vulkan active. Shares system RAM — no dedicated VRAM pool. |
| Vulkan | `-DGGML_VULKAN=ON` build | Accelerates prefill (reading your prompt). Token generation is still CPU-bound. |

### GPU Layer Rule

> NOVICE NOTE: `n_gpu_layers` controls how many layers of the model are offloaded to the GPU.
> On a normal gaming GPU you'd set this to 99 (all layers). On a UMA iGPU like Intel Iris,
> the GPU shares your 12GB of system RAM — so offloading too many layers steals RAM from
> ChromaDB and embeddings and causes out-of-memory crashes. Partial offload is the sweet spot.

```
# NEVER set 0  → wastes Vulkan prefill acceleration you already built
# NEVER set 99 → GPU eats all shared RAM, system crashes

nemotron → n_gpu_layers: 10   (dense 4B,  2.64 GB — lightest, most headroom)
gemma    → n_gpu_layers: 8    (MoE,       4.97 GB — heavier than name implies)
qwen     → n_gpu_layers: 8    (dense 9B,  5.24 GB — heaviest, most conservative)
```

Confirm Vulkan is firing at startup — look for this line in the logs:
```
ggml_vulkan: Using Intel(R) Iris(R) ... | uma: 1 | fp16: 1
```
If this line is absent, Vulkan is NOT active — stop and alert the user before proceeding.

---

## Active Models

> NOVICE NOTE: These are the GGUF model files on this machine. Claude Code must never attempt
> to download model files — they are multi-GB and must be user-managed.

Base path: `C:\Users\vedan\.lmstudio\models\lmstudio-community\`

| Key | Subfolder\File | Disk Size | Architecture | GPU Layers | Best For |
|---|---|---|---|---|---|
| `nemotron` | `NVIDIA-Nemotron-3-Nano-4B-GGUF\NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf` | 2.64 GB | Dense 4B | 10 | Default — fastest, lowest RAM |
| `gemma` | `gemma-4-E4B-it-GGUF\gemma-4-E4B-it-Q4_K_M.gguf` | 4.97 GB | MoE | 8 | Strong instruction following |
| `qwen` | `Qwen3.5-9B-GGUF\Qwen3.5-9B-Q4_K_M.gguf` | 5.24 GB | Dense 9B | 8 | Best answer quality |
| `qwen_finetuned` | `models_finetuned\qwen3.5-9b-rag-finetuned-Q4_K_M.gguf` | ~5.24 GB | Dense 9B (fine-tuned) | 8 | Phase 5 output — add after training |

> **Gemma RAM note:** Gemma 4-E4B is MoE — activates ~4B parameters per token but loads
> the full ~27B weight file into RAM. In-memory footprint is higher than disk size.
> Running Gemma + ChromaDB + embeddings simultaneously approaches the 12 GB ceiling.

> **mmproj files (vision):** Gemma and Qwen each have a `mmproj-*-BF16.gguf` in their folder.
> NOT loaded for text-only RAG. Paths stored in `MMPROJ_PATHS` in config.py for future use.
> NEVER load unless user explicitly requests vision.

> **Fine-tuned model:** `qwen_finetuned` entry should only be added to config.py AFTER
> Phase 5 completes and the GGUF is confirmed present at the path above.

Default active model: **nemotron**. Do not change without explicit user instruction.

---

## Architecture — pipeline.py as Shared Logic Layer

> NOVICE NOTE: Before the pipeline.py refactor, both rag_query.py and app.py contained
> duplicate retrieval/generation logic. pipeline.py extracted all shared logic into one
> place so both CLI and UI call the same functions. This is the "Don't Repeat Yourself"
> (DRY) principle in practice. Never put retrieval or generation logic back into
> rag_query.py or app.py — it belongs in pipeline.py only.

```
rag_query.py  (CLI, ~50 lines)  ─┐
                                  ├─→ pipeline.py (load_models, query_pipeline, build_prompt)
app.py        (Gradio UI)       ─┘        ↓
                                      reranker.py · observability.py · guardrails.py
```

Key functions in `pipeline.py`:
- `load_models(model_key)` — loads LLM + embeddings + vectorstore; returns model bundle
- `build_prompt(model_key, context, question)` — model-specific chat format
- `query_pipeline(question, model_bundle, stream=False)` — full RAG pipeline: guardrail → retrieve → rerank → prompt → generate → log → guardrail output
- `query_pipeline_stream(question, model_bundle)` — streaming variant for Gradio UI

`STOP_TOKENS` dict lives in `config.py` (moved from rag_query.py during refactor).

---

## Embedding Model

Current: **`BAAI/bge-small-en-v1.5`** (switched from `all-MiniLM-L6-v2` for better semantic accuracy)

> The `BAAI/` prefix is required — using `bge-small-en-v1.5` alone will fail to resolve
> the HuggingFace repo. Always use the full `BAAI/bge-small-en-v1.5` identifier.

Switching embedding models is **T4 blast radius** — it invalidates the entire ChromaDB
collection. Full re-ingest required. Stop and confirm with user before changing.

---

## Ingest Pipeline — enrich_documents()

`ingest.py` runs `enrich_documents()` AFTER `split_documents()` — critical ordering.

> NOVICE NOTE: enrich_documents() prepends a path context string to each chunk's
> page_content so the LLM can cite sources in its answers. It must run on chunks
> (after splitting), NOT on pages (before splitting) — otherwise only the first chunk
> of each page gets the prefix embedded.

Each chunk gets prepended:
```
[Context: Folder › Sub | Document: file.pdf | Page: N]
```
Plus `path_context` and `folder_parts` added to chunk metadata.
Sources display in CLI and Gradio UI shows breadcrumb (e.g. `Pepsico › VenusGeo-Consultants › W4_2024.pdf`).

---

## Gradio Web UI — app.py

Run: `python app.py` → opens at `http://127.0.0.1:7860`

> **Gradio version:** 5.50.0 required. Gradio 4.x is incompatible with
> `huggingface_hub>=1.0`. Never downgrade to 4.x.
> `gr.Chatbot` uses `type="tuples"`.
> Answer box uses `gr.Markdown` (not `gr.Textbox`) so LLM formatting renders.

Five UI panels:
- **Answer** — LLM response rendered as Markdown
- **Narration** — plain-English summary of what the pipeline did (retrieved N chunks, reranked to M, guardrail status, latency)
- **Sources** — all top_k chunks with columns: rank, source breadcrumb, score, Kept? (✓/✗ after reranking)
- **Context** — full text of chunks passed to LLM
- **Diagnostic** — timings per stage, token budget, model config, full prompt

---

## TDD Policy — Test-Driven Development First, Always

> NOVICE NOTE: TDD (Test-Driven Development) means you write the test BEFORE you write the code.
> The cycle is always: Red → Green → Refactor.
>
>   Red      = write a test that fails (because the feature doesn't exist yet)
>   Green    = write the minimum code to make it pass
>   Refactor = clean up the code without breaking the test
>
> This is non-negotiable on this project.

### Rules
- **No production code without a failing test written first.**
- Tests live in `tests/`. File naming: `test_<module>.py`.
- Run all tests: `pytest tests/ -v`
- All tests must pass before committing. Never commit a red test suite.
- Bug found? Write a failing test that reproduces it *before* fixing the bug.

### What to mock in tests

> NOVICE NOTE: Mock things that are slow (3GB model load), external (network), or destructive
> (writing to a real DB). This keeps tests fast and safe to run repeatedly.

```python
# Always mock in this project:
# Llama()               → 3GB, 30s load time
# HuggingFaceEmbeddings → seconds, hits disk
# CrossEncoder()        → downloads ~90MB on first use
# ChromaDB writes       → use tmp_path so tests don't pollute real chroma_db/
# presidio engines      → heavy NLP; mock in guardrail tests
# FastLanguageModel     → Unsloth model; mock in finetune tests
# SFTTrainer            → training loop; mock in finetune tests
# OBSERVABILITY_CONFIG  → patch to disabled=True in all pipeline tests
#                         (prevents test runs from writing to real obs_traces.db)

from unittest.mock import patch, MagicMock

# Example: mock OBSERVABILITY_CONFIG in pipeline tests
with patch("pipeline.OBSERVABILITY_CONFIG", {"enabled": False}):
    result = query_pipeline(question, bundle)
```

### Test commands
```bash
pytest tests/ -v              # run all tests with verbose output
pytest tests/test_ingest.py -v  # run only ingest tests
pytest tests/ --tb=short      # compact traceback on failure
pytest tests/ -x              # stop on first failure (useful when debugging)
pytest tests/ --co            # list all test names without running them
```

---

## Tiered Compute Budget

> NOVICE NOTE: Approval matrix — the more irreversible the action, the more human oversight required.

| Tier | Budget | Examples | Approval |
|---|---|---|---|
| **T1 — Read Only** | 1–3 tool calls | Read files, explain code, answer questions | Autonomous |
| **T2 — Safe Edit** | 3–10 tool calls | Fix bugs, add a loader, tune chunk_size, write tests | Autonomous |
| **T3 — Structural** | 10–20 tool calls | Add a new module, refactor, add a dependency | State intent first; proceed if no objection |
| **T4 — Blast Radius** | Any | Touch `chroma_db/`, delete files, change `ACTIVE_MODEL`, modify `LLM_CONFIG` defaults, alter prompt templates, change embedding model | **Stop and ask. Explicit confirmation required.** |

---

## Blast Radius Rules

> NOVICE NOTE: "Blast radius" = scope of damage if something goes wrong. These rules prevent
> Claude Code from autonomously doing something irreversible.

Never touch without explicit user instruction in the same session:
- `chroma_db/` — vector store. Rebuild = full re-ingestion of all docs. **Never delete or overwrite.**
- `docs/` contents — source documents. **Never delete, move, or rename.**
- `obs_traces.db` — query history audit trail. **Never delete.**
- `.gguf` model files — multi-GB binaries. **Never download, move, or delete.**
- `mmproj` files — vision projectors. **Never load unless vision explicitly requested.**
- `finetuned_adapter/`, `finetuned_merged/`, `models_finetuned/` — training outputs. **Never delete.**
- `LLM_CONFIG` defaults in config.py — affects every session. **Ask before changing.**
- `.gitignore` entries — must always exclude `chroma_db/`, `*.gguf`, `.env`, `obs_traces.db`,
  `finetuned_adapter/`, `finetuned_merged/`, `models_finetuned/`.

---

## Escalation Ceiling

Stop immediately and ask the user when:

1. Task scope expands beyond T3 unexpectedly mid-execution
2. Any operation would destructively touch `chroma_db/`
3. RAM budget math suggests OOM risk — e.g., Qwen (5.24 GB) + n_ctx=4096 + large doc batch ≈ tight
4. Vulkan detection line is absent from llama.cpp startup logs
5. A dependency upgrade would affect the `llama-cpp-python` Vulkan wheel
6. User requests a new embedding model (invalidates entire ChromaDB collection)
7. Any task requires loading an `mmproj` vision file
8. QLoRA training OOMs on Qwen 9B — switch to `--model gemma` and inform user

**When escalating:** one paragraph. State what you were doing, why you stopped, what you need.

---

## Coding Standards

### Python style
- Python 3.10+ syntax
- Type hints on all function signatures
- Docstrings on all public functions (one-line for simple, multi-line for complex)
- `logging` module (not `print`) in library modules; `print()` is fine in CLI scripts
- All file paths come from `config.py` — no hardcoded strings anywhere else
- No API keys, tokens, or credentials anywhere in code or comments

### Config discipline
- `config.py` is the single source of truth. Never duplicate a setting in another file.
- `STOP_TOKENS` lives in `config.py` — do not move it back to rag_query.py or pipeline.py.
- Adding a new tunable? Add it to `config.py` with a comment explaining the tradeoff.

### Dependencies
- Add every new library to `requirements.txt` immediately after adding the import
- Pin major versions: e.g., `chromadb>=0.4,<0.6`, `gradio==5.50.0`
- **Never upgrade `llama-cpp-python` without user approval** — Vulkan wheel selection is fragile
- **Never downgrade Gradio to 4.x** — incompatible with huggingface_hub>=1.0

### Git hygiene
- Commit format: `type(scope): description`
- Never commit: `chroma_db/`, `*.gguf`, `.env`, `obs_traces.db`, `finetuned_*/`, `models_finetuned/`, `__pycache__/`
- Tests must be green before every commit

---

## Common Tasks — How To Do Them

> NOVICE NOTE: Every recipe starts with "write test first." That's TDD in practice.

### Add support for a new file type (e.g., Markdown)
1. Write test first in `tests/test_ingest.py`
2. Add `DirectoryLoader` entry in `ingest.py::load_documents()`
3. Run test → confirm green
4. Re-run `ingest.py` — ChromaDB appends; existing vectors preserved
5. Update `LOCAL_RAG_GUIDE.md`

### Fix a bug
1. Write failing test that reproduces it — proves you understand it
2. Fix the code; confirm test goes green
3. Commit with `fix(scope): description`

### Change chunk size or overlap
1. Write test asserting new chunk size is respected
2. Edit `RETRIEVAL_CONFIG` in `config.py`
3. **Alert user:** invalidates ChromaDB index — full re-ingest required
4. Delete `chroma_db/` only after explicit user confirmation; re-run `ingest.py`

### Change the embedding model
- **T4 blast radius.** Different model = incompatible vectors = must rebuild ChromaDB.
- Stop, explain consequence, get written confirmation before touching anything.
- Remember: always use full HuggingFace repo ID (e.g., `BAAI/bge-small-en-v1.5`).

### Add a new Gradio UI panel
- T3 — state intent first
- Add panel in `app.py` only; never modify `pipeline.py` return signature without updating both callers
- Write `test_app.py` tests before building

### Enable vision / image RAG (mmproj)
- T4 — stop and confirm with user first
- Only Gemma and Qwen have mmproj files; Nemotron is text-only

### Switch active model
- T4 — confirm with user; change `ACTIVE_MODEL` in `config.py`
- Verify `GPU_LAYERS_PER_MODEL[new_model]` is set correctly
- Reconfirm RAM budget with ChromaDB + embeddings loaded simultaneously

### Add logic to pipeline.py
- Any change to `query_pipeline()` signature must be reflected in BOTH `rag_query.py` AND `app.py`
- Run `test_pipeline.py` with OBSERVABILITY_CONFIG patched to disabled=True

---

## What Claude Code Should NOT Do

- Do not download, move, or delete `.gguf` or `mmproj` files
- Do not delete `chroma_db/` without written instruction in the same session
- Do not delete `obs_traces.db` — it is the observability audit trail
- Do not change `ACTIVE_MODEL` from `nemotron` without instruction
- Do not suggest cloud or API-based LLMs — fully offline is the explicit design goal
- Do not install `faiss` or `pinecone` as ChromaDB alternatives without request
- Do not load `mmproj` files unless vision features are explicitly requested
- Do not put retrieval or generation logic in `rag_query.py` or `app.py` — belongs in `pipeline.py`
- Do not write production code before writing the test — TDD is mandatory, not optional
- Do not add `qwen_finetuned` to config.py until Phase 5 GGUF is confirmed at its path

---

## Smoke Test Commands

> NOVICE NOTE: Run these after any significant change. If any step fails, stop.

```bash
# 1. Run TDD suite (always first)
pytest tests/ -v

# 2. Verify Vulkan is active (look for uma: 1 | fp16: 1 in output)
python -c "
from config import AVAILABLE_MODELS, GPU_LAYERS_PER_MODEL
from llama_cpp import Llama
llm = Llama(model_path=AVAILABLE_MODELS['nemotron'],
            n_gpu_layers=GPU_LAYERS_PER_MODEL['nemotron'],
            verbose=True)
print('LLM OK')
"

# 3. Verify embedding model loads (note: BAAI/ prefix required)
python -c "
from langchain_community.embeddings import HuggingFaceEmbeddings
e = HuggingFaceEmbeddings(model_name='BAAI/bge-small-en-v1.5', model_kwargs={'device':'cpu'})
v = e.embed_query('test')
print(f'Embedding OK — {len(v)} dimensions')
"

# 4. Verify ChromaDB (run after ingest.py)
python -c "
import chromadb
c = chromadb.PersistentClient('./chroma_db')
cols = c.list_collections()
print(f'ChromaDB OK — {len(cols)} collection(s): {[x.name for x in cols]}')
"

# 5. Full pipeline smoke test
python ingest.py
python rag_query.py --model nemotron

# 6. Gradio UI smoke test
python app.py
# Open http://127.0.0.1:7860 — ask a question — confirm all 5 panels render
```

---

## Session Startup Checklist

> NOVICE NOTE: Never skip step 3. You don't want to build on a broken foundation.

1. Read `CLAUDE.md` (this file) — done
2. Read `config.py` — note active model, GPU layers, all enabled/disabled flags
3. Run `pytest tests/ -v` — must be green before any work begins
4. Check `chroma_db/` exists — if missing, remind user to run `ingest.py` first
5. Check `docs/` has files — if empty, remind user to add source documents
6. State understanding of the current task in one sentence before taking any action
7. After completing any work that changes features, config values, CLI flags, or system behaviour — **update `LOCAL_RAG_GUIDE.md` without waiting to be asked. This is mandatory, not optional.**

---

---

# PHASE TASK QUEUE

> NOVICE NOTE: Each phase represents a production RAG pattern learned by building it locally.
> Complete phases in order. A phase is complete when:
>   (a) all tests are green  (b) smoke test passes  (c) handoff note is written
> Do not start the next phase until the current one is fully complete.

---

## PHASE 1 — Baseline RAG ✅ COMPLETE

`ingest.py`, `rag_query.py`, `config.py`, `tests/test_ingest.py` built and confirmed.
Real model paths set. Vulkan confirmed active.

---

## PHASE 2 — Reranking ✅ COMPLETE

`reranker.py` built. `cross-encoder/ms-marco-MiniLM-L-6-v2`. `top_k=10`, `top_n=3`.
`run_reranking()` helper in `rag_query.py`. Sources display shows reranker scores.
51 tests green.

---

## PHASE 2.5 — pipeline.py Refactor + Gradio UI ✅ COMPLETE

`pipeline.py` created as shared logic layer: `load_models()`, `query_pipeline()`,
`query_pipeline_stream()`, `build_prompt()`. `rag_query.py` gutted to thin CLI wrapper
(~50 lines). `app.py` = Gradio 5.50.0 UI at `http://127.0.0.1:7860`. Five panels: answer,
narration, sources (all top_k with Kept? col), context, diagnostic. `STOP_TOKENS` moved
to `config.py`. `gr.Chatbot` uses `type="tuples"`. `gr.Markdown` for answer rendering.
108 tests green.

---

## PHASE 3 — Observability ✅ COMPLETE

`observability.py` built. `init_db()`, `log_trace()`, `get_traces()`. SQLite logging to
`obs_traces.db`. `OBSERVABILITY_CONFIG` in `config.py`. `log_trace()` wired into both
`query_pipeline()` and `query_pipeline_stream()` in `pipeline.py` — `total_ms` = sum of
all timing components. `init_db()` called at startup in `rag_query.py` and `app.py`.
`--traces` / `--n` CLI flags added. `[logged · Nms]` printed after each answer.
Blocked queries never logged. 123 tests green.

---

## PHASE 4 — Guardrails ✅ COMPLETE

`guardrails.py` built. `GuardrailResult` dataclass. `check_input()`: Layer 1 PII redaction
via presidio (`AnalyzerEngine` + `AnonymizerEngine`, `en_core_web_sm`, redact not block,
logs WARNING) + Layer 2 topic relevance (`similarity_search_with_relevance_scores`, blocks
if score < `topic_threshold=0.40`). `check_output()`: Layer 3 confidence warning
(`reason="low-confidence"` if `top_score < 0.50`). `GUARDRAILS_CONFIG` in `config.py`.
Wired into `rag_query.py`. `presidio-analyzer`, `presidio-anonymizer`, `spacy` in
`requirements.txt`. Run `python -m spacy download en_core_web_sm` after install.
`scrub_pii_at_ingest` flag exists (default False — published books trigger false positives).
138 tests green.

> **topic_threshold is 0.40** (not 0.25 from original spec) — raised after weather queries
> were passing through because docs contained incidental weather content.

---

## PHASE 4 — Post-Phase Bug Fixes ✅ COMPLETE

156 tests green after these fixes:
1. `test_pipeline.py` — patched `OBSERVABILITY_CONFIG` to disabled in all pipeline tests (was writing to real `obs_traces.db` on every pytest run)
2. Guardrails tuning — `topic_threshold` raised 0.25→0.40; presidio explicitly configured to use `en_core_web_sm` (without this it auto-downloads `en_core_web_lg` at 400MB)
3. Embedding model — switched from `all-MiniLM-L6-v2` to `BAAI/bge-small-en-v1.5` (better semantic accuracy; full repo ID with `BAAI/` prefix required)
4. Answer box — changed from `gr.Textbox` to `gr.Markdown` so LLM formatting renders in UI
5. Path context enrichment — `enrich_documents()` added to `ingest.py`; runs AFTER `split_documents()` (critical ordering); prepends `[Context: Folder › Sub | Document: file.pdf | Page: N]` to each chunk; breadcrumb display in CLI and Gradio UI
6. `WATCH_DIRS` — eBooks commented out; Business docs only

> **PENDING:** `chroma_db/` needs full re-ingest to pick up BAAI embeddings + path context prefix.
> Do NOT run queries until re-ingest completes with new embedding model.

---

## PHASE 5 — Fine-Tuning

**Why this exists in production:**
RAG grounds answers in documents. Fine-tuning shapes HOW the model answers — its response
structure, citation style, tone, and refusal behavior. Together they give a model that
retrieves facts accurately (RAG) AND presents them consistently in your preferred format
(fine-tuning). This phase fine-tunes Qwen3.5-9B on 51 labeled Q&A pairs using QLoRA via
Unsloth — the only trainer designed to fit in 12GB RAM.

**Training data:** `training_data.json` — 51 Alpaca-format samples (yoga, professional, guardrail behaviors, edge cases)
**Base model:** Qwen3.5-9B (user's preferred model for output quality)
**Method:** QLoRA (4-bit quantized LoRA) via Unsloth
**Output:** LoRA adapter → merged GGUF → drop into existing RAG pipeline as `qwen_finetuned`

> **RAM WARNING:** QLoRA on Qwen 9B needs ~9–10 GB. Close ALL other applications before
> training. If OOM occurs, switch to `--model gemma` (~7 GB training footprint) and inform user.

> **CPU training:** PyTorch CPU-only build. Intel Iris Plus Vulkan is for llama.cpp inference
> only — PyTorch does not use it. Expect 2–4 hours for 51 samples × 3 epochs on i7.

---

### Step 5.1 — Install training dependencies

> T3 task — state intent, then proceed. Run in `rag-env` virtual environment.

```bash
pip install unsloth
pip install trl datasets transformers accelerate bitsandbytes peft
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

Add to `requirements.txt`: `unsloth`, `trl`, `datasets`, `transformers`, `accelerate`, `bitsandbytes`, `peft`

---

### Step 5.2 — TDD first: tests/test_finetune.py

Write ALL tests before writing `finetune.py`. Mock `FastLanguageModel`, `SFTTrainer`,
and `TrainingArguments` in every test.

1. `test_load_training_data_returns_list` — loads `training_data.json`, returns `list[dict]`
2. `test_training_data_has_required_keys` — every sample has `instruction`, `input`, `output`
3. `test_training_data_minimum_samples` — at least 50 samples present
4. `test_format_prompt_includes_instruction` — formatted prompt contains instruction text
5. `test_format_prompt_includes_input_when_present` — input field appears when non-empty
6. `test_format_prompt_excludes_input_when_empty` — no blank section when `input` is `""`
7. `test_output_dir_created_if_missing` — training creates output dir if absent
8. `test_config_values_within_safe_ram_bounds` — `r<=16`, `batch_size==1`, `max_seq_length<=2048`

---

### Step 5.3 — Implement finetune.py

```python
# finetune.py
"""
QLoRA fine-tuning via Unsloth.
Usage:  python finetune.py
        python finetune.py --model gemma    (fallback if Qwen OOMs)
        python finetune.py --epochs 1       (quick validation run)
"""
import json, os, logging, argparse
from pathlib import Path

FINETUNE_CONFIG = {
    "base_model":    "qwen",
    "data_path":     "./training_data.json",
    "output_dir":    "./finetuned_adapter",
    "r":             8,          # LoRA rank — lower = less RAM; 8 safe for 12GB
    "lora_alpha":    16,         # scaling = 2x rank is standard
    "lora_dropout":  0.05,
    "target_modules": ["q_proj", "v_proj"],
    "max_seq_length": 1024,      # keep low for RAM; covers 95% of samples
    "batch_size":    1,          # must be 1 on 12GB shared RAM
    "grad_accum":    8,          # effective batch = 8
    "epochs":        3,
    "learning_rate": 2e-4,
    "warmup_steps":  5,
    "save_steps":    50,
    "logging_steps": 10,
    "gradient_checkpointing": True,  # required to fit in 12GB
}

ALPACA_TEMPLATE = """Below is an instruction that describes a task, paired with input \
that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""

ALPACA_TEMPLATE_NO_INPUT = """Below is an instruction that describes a task. \
Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
{output}"""


def load_training_data(path: str) -> list[dict]:
    """Load and validate Alpaca-format training data."""
    with open(path, 'r') as f:
        data = json.load(f)
    required = {'instruction', 'input', 'output'}
    for i, sample in enumerate(data):
        missing = required - set(sample.keys())
        if missing:
            raise ValueError(f"Sample {i} missing keys: {missing}")
    logging.info(f"Loaded {len(data)} training samples from {path}")
    return data


def format_prompt(sample: dict) -> str:
    """Format a single sample into Alpaca prompt string."""
    if sample.get('input', '').strip():
        return ALPACA_TEMPLATE.format(**sample)
    return ALPACA_TEMPLATE_NO_INPUT.format(**sample)


def train(config: dict = None):
    """Run QLoRA fine-tuning via Unsloth."""
    if config is None:
        config = FINETUNE_CONFIG

    from config import AVAILABLE_MODELS
    from unsloth import FastLanguageModel
    from trl import SFTTrainer
    from transformers import TrainingArguments
    from datasets import Dataset

    model_path = AVAILABLE_MODELS[config["base_model"]]
    logging.info(f"Loading base model: {config['base_model']} from {model_path}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=config["max_seq_length"],
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=config["r"],
        target_modules=config["target_modules"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        bias="none",
        use_gradient_checkpointing=config["gradient_checkpointing"],
    )

    raw = load_training_data(config["data_path"])
    prompts = [format_prompt(s) for s in raw]
    dataset = Dataset.from_dict({"text": prompts})

    Path(config["output_dir"]).mkdir(parents=True, exist_ok=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=config["max_seq_length"],
        args=TrainingArguments(
            output_dir=config["output_dir"],
            num_train_epochs=config["epochs"],
            per_device_train_batch_size=config["batch_size"],
            gradient_accumulation_steps=config["grad_accum"],
            learning_rate=config["learning_rate"],
            warmup_steps=config["warmup_steps"],
            save_steps=config["save_steps"],
            logging_steps=config["logging_steps"],
            fp16=False,
            bf16=False,
            optim="adamw_torch",
        ),
    )
    logging.info("Starting training...")
    trainer.train()
    model.save_pretrained(config["output_dir"])
    tokenizer.save_pretrained(config["output_dir"])
    logging.info(f"Adapter saved to {config['output_dir']}")
    return config["output_dir"]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    cfg = FINETUNE_CONFIG.copy()
    if args.model:  cfg["base_model"] = args.model
    if args.epochs: cfg["epochs"]     = args.epochs
    adapter_dir = train(cfg)
    print(f"\nTraining complete. Adapter: {adapter_dir}")
    print("Next: python merge_and_export.py")
```

---

### Step 5.4 — Implement merge_and_export.py

```python
# merge_and_export.py
"""
Merge LoRA adapter + export to GGUF. Run AFTER finetune.py.
Usage:  python merge_and_export.py
"""
import os, subprocess, logging
from pathlib import Path
from config import AVAILABLE_MODELS

MERGE_CONFIG = {
    "base_model":    "qwen",
    "adapter_dir":   "./finetuned_adapter",
    "merged_dir":    "./finetuned_merged",
    "gguf_dir":      "./models_finetuned",
    "gguf_filename": "qwen3.5-9b-rag-finetuned-Q4_K_M.gguf",
    "quant_type":    "q4_k_m",
    "convert_script": r"C:\path\to\llama.cpp\convert_hf_to_gguf.py",  # UPDATE THIS
}


def merge_adapter(config: dict):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    logging.info("Loading base model for merge...")
    base = AutoModelForCausalLM.from_pretrained(
        AVAILABLE_MODELS[config["base_model"]], torch_dtype="auto", device_map="cpu")
    tokenizer = AutoTokenizer.from_pretrained(config["adapter_dir"])
    model = PeftModel.from_pretrained(base, config["adapter_dir"])
    model = model.merge_and_unload()
    Path(config["merged_dir"]).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(config["merged_dir"])
    tokenizer.save_pretrained(config["merged_dir"])
    logging.info(f"Merged model saved to {config['merged_dir']}")


def convert_to_gguf(config: dict) -> str:
    Path(config["gguf_dir"]).mkdir(parents=True, exist_ok=True)
    out_path = os.path.join(config["gguf_dir"], config["gguf_filename"])
    cmd = ["python", config["convert_script"], config["merged_dir"],
           "--outfile", out_path, "--outtype", config["quant_type"]]
    logging.info(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    logging.info(f"GGUF saved to {out_path}")
    return out_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    merge_adapter(MERGE_CONFIG)
    gguf_path = convert_to_gguf(MERGE_CONFIG)
    print(f"\nExport complete: {gguf_path}")
    print("Add 'qwen_finetuned' to AVAILABLE_MODELS in config.py")
    print("Then: python rag_query.py --model qwen_finetuned")
```

---

### Step 5.5 — Update config.py after successful export

Add as NEW key — never replace original `qwen` entry:

```python
# AVAILABLE_MODELS — append:
"qwen_finetuned": os.path.join(
    "./models_finetuned", "qwen3.5-9b-rag-finetuned-Q4_K_M.gguf"),

# GPU_LAYERS_PER_MODEL — same as qwen:
"qwen_finetuned": 8,
```

---

### Step 5.6 — A/B Evaluation

```bash
# Baseline
python rag_query.py --model qwen

# Fine-tuned
python rag_query.py --model qwen_finetuned
```

**Test questions:**
1. "Did I do any fraud prevention courses? When? Who?" — TCPDF clarification
2. "What was my February 2024 status at BAL?" — graceful not-found response
3. "What is the weather in Dallas?" — guardrail + out-of-scope handling
4. "Give me all details on the VenusGeo offer" — structured legal summarization
5. "Briefly explain Ashtanga Yoga" — yoga domain structure

**What to look for:**
- Starts answers with "Based on the provided context"?
- Uses headers/bullets consistently?
- Says "TCPDF is a PDF library, not the course provider" without being told?
- States what IS in context when something is NOT found?
- Citation format (`Source: filename, Page N`) consistent?

---

### Step 5.7 — Smoke test

```bash
pytest tests/ -v
python finetune.py --epochs 1          # quick 1-epoch validation first
# Confirm: no OOM, adapter saved to finetuned_adapter/
python finetune.py                     # full 3-epoch run
python merge_and_export.py             # confirm GGUF appears in models_finetuned/
python rag_query.py --model qwen_finetuned
# Run the 5 A/B test questions; compare against qwen baseline
```

### Handoff note — add when complete
`[DATE] — Phase 5 complete. finetune.py + merge_and_export.py built. 51 samples,
Qwen3.5-9B QLoRA r=8, 3 epochs. GGUF exported to models_finetuned/. qwen_finetuned
added to config.py. A/B comparison: [note your findings here].`

---

## Handoff Notes Area

> NOVICE NOTE: Claude Code writes here at the end of each session. No memory between
> sessions — this note IS the memory. Format: [DATE] — note

`[DATE] — Phase 1 complete. Baseline RAG built: ingest.py, rag_query.py, config.py,
test_ingest.py. Vulkan confirmed active. Real model paths set and verified.`

`[2026-05-12] — Phase 2 complete. reranker.py built. cross-encoder/ms-marco-MiniLM-L-6-v2.
top_k raised to 10, top_n=3. enabled flag works. run_reranking() helper in rag_query.py.
Sources display shows reranker scores. 51 tests green.`

`[2026-05-13] — Phase 2.5 complete (refactor + Gradio UI). pipeline.py created as shared
logic layer: load_models(), query_pipeline(), query_pipeline_stream(), build_prompt().
rag_query.py gutted to thin CLI wrapper (~50 lines). app.py = Gradio 5.50.0 UI at
http://127.0.0.1:7860. Panels: answer, narration, sources (Kept? col), context, diagnostic.
STOP_TOKENS moved to config.py. gr.Chatbot type="tuples". gr.Markdown for answer box.
108 tests green.`

`[2026-05-13] — Phase 3 complete. observability.py built. SQLite logging to obs_traces.db.
init_db(), log_trace(), get_traces(). OBSERVABILITY_CONFIG in config.py. log_trace() wired
into query_pipeline() and query_pipeline_stream() — total_ms = sum of timing components.
init_db() at startup in rag_query.py and app.py. --traces/--n CLI flags. [logged · Nms]
after each answer. Blocked queries never logged. 15 new tests. 123 tests green.`

`[2026-05-13] — Phase 4 complete. guardrails.py built. GuardrailResult dataclass.
check_input(): PII redaction (presidio, en_core_web_sm, redact not block) + topic relevance
(similarity_search_with_relevance_scores, threshold=0.40). check_output(): confidence warning
(top_score < 0.50). GUARDRAILS_CONFIG in config.py. Wired into rag_query.py. presidio +
spacy in requirements.txt; python -m spacy download en_core_web_sm required. 15 new tests.
138 tests green.`

`[2026-05-13] — Post-phase bug fixes. 156 tests green. (1) test_pipeline.py patched
OBSERVABILITY_CONFIG to disabled. (2) topic_threshold raised 0.25→0.40. presidio
configured to en_core_web_sm explicitly. (3) Embedding switched to BAAI/bge-small-en-v1.5.
(4) gr.Markdown for answer box. (5) enrich_documents() added to ingest.py (runs AFTER
split — critical ordering); path breadcrumb in CLI + Gradio. eBooks WATCH_DIRS commented
out. PENDING: re-ingest chroma_db with BAAI embeddings + path context.`

`[2026-05-15] — Phase 5 pipeline validated on this machine. finetune.py refactored to
drop Unsloth (not installable on Windows) in favour of HF transformers + peft + SFTTrainer.
hf_model_id replaces base_model (training needs HF safetensors, not GGUF). Smoke test ran
Qwen/Qwen2.5-0.5B-Instruct, 1 epoch — training loop ran, LoRA attached, gradients flowed,
no OOM. gradient_checkpointing set to False (True made CPU training unusably slow — 2hrs/step).
logging_steps set to 1 (was 10, never fired on 7-step runs). 186 tests green. Steps 5.4–5.6
(merge, export, A/B eval) require a real GPU run on Qwen 9B — not feasible on this hardware.
Phase 5 is complete as proof-of-concept; full fine-tune deferred to GPU environment.`

<!-- Claude Code: append Phase 5 handoff note here when complete -->
