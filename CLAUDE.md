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
**Purpose:** Fully offline RAG system on a resource-constrained laptop. No cloud APIs. No external
data egress.
**Stack:** Python · llama-cpp-python (Vulkan) · ChromaDB · sentence-transformers · LangChain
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
├── ingest.py              ← Phase 1: chunking → embedding → ChromaDB (index your docs)
├── rag_query.py           ← CLI entry point — thin wrapper over pipeline.py
├── app.py                 ← Gradio web UI — thin wrapper over pipeline.py (python app.py)
├── reranker.py            ← Phase 2: cross-encoder reranking module
├── observability.py       ← Phase 3: SQLite trace logger
├── guardrails.py          ← Phase 4: PII + topic + confidence checks
├── docs/                  ← drop your PDF/TXT/DOCX files here. NEVER delete contents.
├── chroma_db/             ← auto-created vector store. BLAST RADIUS — treat as prod data.
├── obs_traces.db          ← auto-created SQLite log. Never delete. Never commit to git.
├── tests/                 ← TDD test suite. Must exist. Must be green before any commit.
│   ├── test_ingest.py     ← tests for ingest.py and config.py
│   ├── test_pipeline.py   ← tests for pipeline.py (query_pipeline, build_prompt)
│   ├── test_reranker.py   ← tests for reranker.py (Phase 2)
│   ├── test_app.py        ← tests for app.py Gradio UI
│   ├── test_observability.py ← tests for observability.py (Phase 3)
│   └── test_guardrails.py ← tests for guardrails.py (Phase 4)
├── requirements.txt       ← pinned dependencies — every new library goes here immediately
└── .gitignore             ← must exclude: chroma_db/, *.gguf, .env, obs_traces.db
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

> NOVICE NOTE: These are the three GGUF model files already downloaded on this machine via
> LM Studio. Claude Code must never attempt to download model files — they are multi-GB
> and must be user-managed. The paths below are exact and confirmed.

Base path: `C:\Users\vedan\.lmstudio\models\lmstudio-community\`

| Key | Subfolder\File | Disk Size | Architecture | GPU Layers | Best For |
|---|---|---|---|---|---|
| `nemotron` | `NVIDIA-Nemotron-3-Nano-4B-GGUF\NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf` | 2.64 GB | Dense 4B | 10 | Default — fastest, lowest RAM |
| `gemma` | `gemma-4-E4B-it-GGUF\gemma-4-E4B-it-Q4_K_M.gguf` | 4.97 GB | MoE | 8 | Strong instruction following |
| `qwen` | `Qwen3.5-9B-GGUF\Qwen3.5-9B-Q4_K_M.gguf` | 5.24 GB | Dense 9B | 8 | Best answer quality |

> **Gemma RAM note:** Gemma 4-E4B is Mixture-of-Experts — activates ~4B parameters per token
> but loads the full ~27B weight file into RAM. In-memory footprint is higher than disk size.
> Running Gemma + ChromaDB + embeddings simultaneously approaches the 12 GB ceiling.

> **mmproj files (vision):** Gemma and Qwen each have a `mmproj-*-BF16.gguf` in their folder.
> These enable image/vision input. NOT loaded for text-only RAG. Paths stored in
> `MMPROJ_PATHS` in config.py for future use. NEVER load unless user explicitly requests vision.

Default active model: **nemotron**. Do not change without explicit user instruction.

---

## TDD Policy — Test-Driven Development First, Always

> NOVICE NOTE: TDD (Test-Driven Development) means you write the test BEFORE you write the code.
> This seems backwards at first but it forces you to think about what the code should DO
> before thinking about HOW it does it. The cycle is always: Red → Green → Refactor.
>
>   Red    = write a test that fails (because the feature doesn't exist yet)
>   Green  = write the minimum code to make it pass
>   Refactor = clean up the code without breaking the test
>
> This is non-negotiable on this project. Claude Code will not write production code
> without a failing test already in place.

### Rules
- **No production code without a failing test written first.**
- Tests live in `tests/`. File naming: `test_<module>.py` (mirrors the module it tests).
- Run all tests: `pytest tests/ -v`
- All tests must pass before committing. Never commit a red test suite.
- Bug found? Write a failing test that reproduces it *before* fixing the bug.

### What to mock in tests

> NOVICE NOTE: "Mocking" means replacing a real, heavy dependency with a fake lightweight
> stand-in during tests. You mock things that are: slow (loading a 3GB model), external
> (network calls), or destructive (writing to a real database). This keeps tests fast
> and safe to run repeatedly.

```python
# Things to ALWAYS mock in this project:
# -----------------------------------------------
# Llama()              → the real LLM takes 30s to load and uses 3GB RAM
# HuggingFaceEmbeddings → the real embedder takes seconds and hits disk
# CrossEncoder()        → the real reranker downloads ~90MB on first use
# ChromaDB writes       → use tmp_path fixture so tests don't pollute real chroma_db/
# presidio engines      → heavy NLP models; mock in guardrail tests

from unittest.mock import patch, MagicMock

# Example: mocking the LLM
with patch("rag_query.Llama") as mock_llm:
    mock_llm.return_value.return_value = {
        "choices": [{"text": "mocked answer"}]
    }
    # now test your function — it runs instantly, uses no RAM

# Example: mocking embeddings with a fixed 384-dim zero vector
with patch("ingest.HuggingFaceEmbeddings") as mock_emb:
    mock_emb.return_value.embed_documents.return_value = [[0.0] * 384]
    mock_emb.return_value.embed_query.return_value = [0.0] * 384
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

> NOVICE NOTE: This framework tells Claude Code how much autonomy it has for different types
> of tasks. It's like an approval matrix. The key insight: the more irreversible the action,
> the higher the tier, the more human oversight required. Deleting your vector store (which
> took an hour to build) should never happen automatically.

| Tier | Budget | Examples | Approval |
|---|---|---|---|
| **T1 — Read Only** | 1–3 tool calls | Read files, explain code, answer questions about the project | Autonomous |
| **T2 — Safe Edit** | 3–10 tool calls | Fix bugs, add a loader, tune chunk_size, write tests | Autonomous |
| **T3 — Structural** | 10–20 tool calls | Add a new module, refactor a file, add a new dependency | State intent first; proceed if no objection |
| **T4 — Blast Radius** | Any | Touch `chroma_db/`, delete files, change `ACTIVE_MODEL`, modify `LLM_CONFIG` defaults, alter prompt templates | **Stop and ask. Explicit confirmation required.** |

---

## Blast Radius Rules

> NOVICE NOTE: "Blast radius" is borrowed from DevOps — it means the scope of damage if
> something goes wrong. A file you can recreate in seconds has low blast radius. A vector
> store that took an hour to build from 500 documents has high blast radius. These rules
> prevent Claude Code from autonomously doing something irreversible.

Never touch without explicit user instruction in the same session:
- `chroma_db/` — vector store. Rebuild = full re-ingestion of all docs. **Never delete or overwrite.**
- `docs/` contents — your source documents. **Never delete, move, or rename.**
- `obs_traces.db` — your query history. **Never delete.**
- `.gguf` model files — multi-GB binaries. **Never download, move, or delete.**
- `mmproj` files — vision projectors. **Never load unless vision feature explicitly requested.**
- `LLM_CONFIG` defaults in config.py — affects every session. **Ask before changing.**
- `.gitignore` entries — must always exclude `chroma_db/`, `*.gguf`, `.env`, `obs_traces.db`.

---

## Escalation Ceiling

Stop immediately and ask the user when any of these occur:

1. Task scope expands beyond T3 unexpectedly mid-execution
2. Any operation would destructively touch `chroma_db/`
3. RAM budget math suggests OOM risk — e.g., Qwen (5.24 GB) + n_ctx=4096 + large doc batch ≈ tight
4. Vulkan detection line is absent from llama.cpp startup logs
5. A dependency upgrade would affect the `llama-cpp-python` Vulkan wheel
6. User requests a new embedding model (invalidates the entire ChromaDB collection)
7. Any task requires loading an `mmproj` vision file

**When escalating:** one paragraph. State what you were doing, why you stopped, what you need.

---

## Coding Standards

### Python style
- Python 3.10+ syntax
- Type hints on all function signatures — e.g., `def rerank(query: str, docs: list) -> list[tuple]:`
- Docstrings on all public functions (one-line for simple, multi-line for complex)
- `logging` module (not `print`) in library modules; `print()` is fine in CLI scripts
- All file paths come from `config.py` — no hardcoded strings anywhere else
- No API keys, tokens, or credentials anywhere in code or comments

### Config discipline
- `config.py` is the single source of truth. Never duplicate a setting in another file.
- Adding a new tunable? Add it to `config.py` with a comment explaining the tradeoff.

### Dependencies
- Add every new library to `requirements.txt` immediately after adding the import
- Pin major versions: e.g., `chromadb>=0.4,<0.6`
- **Never upgrade `llama-cpp-python` without user approval** — Vulkan wheel selection is fragile

### Git hygiene
- Commit format: `type(scope): description`
  - `feat(reranker): add cross-encoder scoring`
  - `fix(ingest): handle empty docs dir gracefully`
  - `test(guardrails): add PII redaction test`
- Never commit: `chroma_db/`, `*.gguf`, `.env`, `obs_traces.db`, `__pycache__/`
- Tests must be green before every commit — no exceptions

---

## Common Tasks — How To Do Them

> NOVICE NOTE: These are step-by-step recipes for the most frequent changes. Notice that
> every recipe starts with "write test first." That's TDD in practice.

### Add support for a new file type (e.g., Markdown)
1. Write test first in `tests/test_ingest.py` — assert `.md` files are loaded
2. Add a `DirectoryLoader` entry in `ingest.py::load_documents()`
3. Run test → confirm green
4. Re-run `ingest.py` — ChromaDB appends new vectors (existing ones preserved)
5. Update `LOCAL_RAG_GUIDE.md` supported formats list

### Fix a bug
1. Write a failing test that reproduces the bug — this proves you understand it
2. Fix the code
3. Confirm test goes green
4. Commit with `fix(scope): description`

### Change chunk size or overlap
1. Write test asserting the new chunk size is respected
2. Edit `RETRIEVAL_CONFIG` in `config.py`
3. **Alert user:** chunk size change invalidates the ChromaDB index — full re-ingest required
4. Delete `chroma_db/` only after explicit user confirmation
5. Re-run `ingest.py`

### Change the embedding model
- This is **T4 — blast radius.** Different embedding model = incompatible vectors = must rebuild.
- Stop, explain the consequence to the user, get written confirmation before touching anything.

### Add a Gradio web UI
- T3 task — state intent first, wait for acknowledgment
- Create `app.py` alongside `rag_query.py`; do not modify the existing query script
- Write UI behavior tests before building

### Enable vision / image RAG (mmproj)
- T4 — stop and confirm with user first
- Only Gemma and Qwen have mmproj files; Nemotron is text-only
- Requires loading `MMPROJ_PATHS[model]` alongside the main `.gguf`

### Switch active model
- T4 — confirm with user; change `ACTIVE_MODEL` in `config.py`
- Verify `GPU_LAYERS_PER_MODEL[new_model]` is set correctly
- Reconfirm RAM budget won't OOM with ChromaDB + embeddings loaded simultaneously

---

## What Claude Code Should NOT Do

> NOVICE NOTE: Explicit prohibitions prevent well-intentioned mistakes. Claude Code is
> capable of doing all of these things — this list tells it not to.

- Do not download, move, or delete `.gguf` or `mmproj` files — user-managed only
- Do not delete `chroma_db/` without written instruction in the same session
- Do not delete `obs_traces.db` — it is the observability audit trail
- Do not change `ACTIVE_MODEL` from `nemotron` without instruction
- Do not suggest cloud or API-based LLMs — fully offline is the explicit design goal
- Do not install `faiss` or `pinecone` as ChromaDB alternatives without request
- Do not load `mmproj` files unless vision features are explicitly requested
- Do not write production code before writing the test — TDD is mandatory, not optional

---

## Smoke Test Commands

> NOVICE NOTE: Smoke tests are quick checks that the whole system is wired together correctly.
> Run these after any significant change. If any step fails, stop — do not proceed to the
> next phase.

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

# 3. Verify embedding model loads
python -c "
from langchain_community.embeddings import HuggingFaceEmbeddings
e = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2', model_kwargs={'device':'cpu'})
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
```

---

## Session Startup Checklist

> NOVICE NOTE: This checklist runs at the start of every Claude Code session. It ensures
> Claude Code always has a complete picture of the project state before touching anything.
> Step 3 (run tests) is critical — never skip it. You don't want to start building on
> a broken foundation.

1. Read `CLAUDE.md` (this file) — done
2. Read `config.py` — note active model, GPU layers, and all enabled/disabled flags
3. Run `pytest tests/ -v` — must be green before any work begins
4. Check `chroma_db/` exists — if missing, remind user to run `ingest.py` first
5. Check `docs/` has files — if empty, remind user to add source documents
6. State understanding of the current task in one sentence before taking any action
7. After completing any work that changes features, config values, CLI flags, or system behaviour — update `LOCAL_RAG_GUIDE.md` without waiting to be asked. This is mandatory, not optional.

---

---

# PHASE TASK QUEUE

> NOVICE NOTE: This section is the actual work queue. Each phase represents a production
> RAG pattern you are learning by building it locally. Complete phases in order — each
> one builds on the previous. The concept explanation at the top of each phase tells you
> WHY the pattern exists in production, not just HOW to build it.
>
> Claude Code: execute phases in order. A phase is complete when:
>   (a) all tests are green
>   (b) smoke test passes
>   (c) handoff note is written
> Do not start the next phase until the current one is fully complete.

---

## PHASE 1 — Baseline RAG ✅ COMPLETE

`ingest.py`, `rag_query.py`, `config.py`, `tests/test_ingest.py` already built and confirmed.
Real model paths set. Vulkan confirmed active. Proceed to Phase 2.

---

## PHASE 2 — Reranking

**Why this exists in production:**
Vector similarity search is fast but approximate. It compares your question to each chunk
as *separate* embeddings — the question vector vs. the chunk vector — without reading them
together. A cross-encoder reranker fixes this: it reads the question AND the chunk together
in a single pass, producing a much more accurate relevance score. The tradeoff is speed —
so the pattern is always: cast a wide net with vector search (top-10), then rerank to keep
only the best (top-3). This two-stage approach gives you speed AND accuracy.

**New file:** `reranker.py`
**Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (~90 MB, CPU-fast)
**New dep:** `sentence-transformers` → add to `requirements.txt`

### config.py additions
```python
RERANKER_CONFIG = {
    "model":   "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "top_n":   3,      # chunks kept after reranking (passed to LLM)
    "enabled": True,   # set False to bypass reranker — useful for A/B quality comparison
}
# Also update: RETRIEVAL_CONFIG["top_k"] = 10
# Reason: wider candidate pool gives the reranker more to work with
```

### reranker.py — public interface
```python
def rerank(
    query: str,
    docs: list,            # list of LangChain Document objects from retriever
    top_n: int = 3,        # how many to keep after scoring
    model_name: str = None,  # defaults to RERANKER_CONFIG["model"]
) -> list[tuple]:          # returns [(Document, float)] sorted by score descending
```
- Use `CrossEncoder` from `sentence_transformers`
- Score each `(query, doc.page_content)` pair — this is the key step; both go in together
- Sort by score descending; truncate to `top_n`
- If `docs` is empty → return `[]` immediately (guard clause)
- Add `logging.getLogger(__name__)` — log top and bottom score at DEBUG level

### tests/test_reranker.py — TDD: write all tests first (Red), then implement

> NOVICE NOTE: Each test below is a behavioral contract. Writing them first forces you to
> define exactly what rerank() should do in every case — including edge cases like empty
> input — before writing a single line of implementation.

1. `test_returns_same_number_of_chunks` — output count ≤ input count
2. `test_returns_list_of_tuples_with_scores` — each item must be `(Document, float)`
3. `test_orders_by_score_descending` — first score must be ≥ last score
4. `test_single_chunk_does_not_crash` — one chunk input must not raise
5. `test_empty_chunks_returns_empty_list` — empty input → `[]`, not an exception
6. `test_score_is_float` — score field must be Python `float`, not int or string
7. `test_top_n_truncates_results` — passing `top_n=2` returns exactly 2 items
8. `test_disabled_flag_bypasses_reranker` — when `RERANKER_CONFIG["enabled"]` is False,
   `rerank()` must not be called (use `unittest.mock.patch` to assert this)

**Mock `CrossEncoder` in every test** — never load the real 90MB model in the test suite.

### rag_query.py changes
After `docs = retriever.get_relevant_documents(question)`, insert:
```python
if RERANKER_CONFIG["enabled"]:
    ranked = rerank(question, docs, top_n=RERANKER_CONFIG["top_n"])
    docs   = [doc   for doc, score in ranked]
    scores = [score for doc, score in ranked]
else:
    scores = []
```
Update the sources display to show reranker scores:
```
[Sources — reranked]
  1. resume.pdf (page 2)  score: 8.43
  2. notes.txt            score: 3.21
  3. resume.pdf (page 5)  score: 1.07
```

### Smoke test
```bash
pytest tests/ -v
python rag_query.py --model nemotron
# Ask any question — confirm sources show reranker scores
# Then set RERANKER_CONFIG["enabled"] = False and ask the same question
# Compare answer quality — this is how you feel the difference reranking makes
```

### Handoff note — add to Handoff Notes Area when complete
`[DATE] — Phase 2 complete. reranker.py built. cross-encoder/ms-marco-MiniLM-L-6-v2.
top_k raised to 10, top_n=3. enabled flag works. All tests green. Proceed to Phase 3.`

---

## PHASE 3 — Observability

**Why this exists in production:**
When a RAG system gives a wrong answer, how do you debug it? You need to know: What was
the exact question? Which chunks were retrieved? What score did they get? What prompt was
sent to the LLM? How long did generation take? Without logging, debugging is guesswork.
Production systems use tools like LangSmith or Arize for this. We build the same pattern
locally using SQLite — zero dependencies, fully offline, queryable with standard SQL.

**New file:** `observability.py`
**New dep:** none — `sqlite3` is Python standard library
**DB file:** `obs_traces.db` (auto-created on first run, never commit to git)

### config.py additions
```python
OBSERVABILITY_CONFIG = {
    "enabled":    True,
    "db_path":    "./obs_traces.db",
    "log_prompt": True,   # set False to skip storing full prompt text (saves disk space)
}
```

### observability.py — public interface
```python
def init_db() -> None:
    """Create the traces table if it doesn't exist. Call once at startup."""

def log_trace(
    query: str,
    retrieved_chunks: list,   # list of (Document, score) tuples from reranker
    prompt: str,              # full prompt string sent to LLM
    answer: str,              # LLM response text
    model: str,               # model key e.g. "nemotron"
    latency_ms: float,        # total generation time in milliseconds
) -> int:                     # returns the row id (trace_id) of the inserted record

def get_traces(limit: int = 20) -> list[dict]:
    """Return the most recent N traces as a list of dicts — for CLI inspection."""
```

### Database schema — `traces` table
```sql
CREATE TABLE IF NOT EXISTS traces (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,  -- unique trace ID
    timestamp   TEXT,      -- ISO format: "2026-05-12T14:30:00"
    model       TEXT,      -- which model answered: "nemotron", "gemma", "qwen"
    query       TEXT,      -- the user's original question
    top_chunk   TEXT,      -- page_content of the highest-ranked chunk (most relevant doc)
    top_score   REAL,      -- reranker score of that top chunk (NULL if reranker disabled)
    num_chunks  INTEGER,   -- how many chunks were passed to the LLM
    prompt      TEXT,      -- full prompt sent to LLM (NULL if log_prompt=False)
    answer      TEXT,      -- LLM's answer
    latency_ms  REAL       -- how long generation took in milliseconds
);
```

### tests/test_observability.py — TDD: write all tests first (Red), then implement

> NOVICE NOTE: For database tests, always use pytest's `tmp_path` fixture to create a
> temporary database file. This means each test gets a fresh empty DB and your real
> obs_traces.db is never touched during testing.

1. `test_init_db_creates_traces_table` — after `init_db()`, the table must exist
2. `test_log_trace_returns_integer_id` — return value must be an int > 0
3. `test_log_trace_stores_query_and_answer` — query and answer columns must match input
4. `test_log_trace_stores_latency` — latency_ms column must be a float
5. `test_get_traces_returns_list_of_dicts` — return type must be `list[dict]`
6. `test_get_traces_respects_limit` — passing `limit=3` returns at most 3 rows
7. `test_log_prompt_false_stores_null_prompt` — when `log_prompt=False`, prompt column is None
8. `test_disabled_flag_skips_logging` — when `enabled=False`, nothing is written to the DB

### rag_query.py changes
At startup, after imports: call `init_db()`
Wrap the LLM generation call with a timer:
```python
import time
start      = time.time()
response   = llm(prompt, ...)           # existing generation call
latency_ms = (time.time() - start) * 1000

if OBSERVABILITY_CONFIG["enabled"]:
    log_trace(
        query=question,
        retrieved_chunks=ranked,        # (Document, score) list from reranker
        prompt=prompt,
        answer=answer,
        model=model_key,
        latency_ms=latency_ms,
    )
```
After printing the answer, print: `[logged · {latency_ms:.0f}ms]`

### Bonus: `--traces` CLI flag
Add to `rag_query.py` argument parser:
```bash
python rag_query.py --traces        # print last 10 traces as a table, then exit
python rag_query.py --traces --n 25 # print last 25 traces
```

### Smoke test
```bash
pytest tests/ -v
python rag_query.py --model nemotron
# Ask a question — confirm "[logged · NNNms]" appears after the answer
python rag_query.py --traces
# Confirm: table shows query, model, top_score, latency_ms, truncated answer
```

### Handoff note — add to Handoff Notes Area when complete
`[DATE] — Phase 3 complete. observability.py built. SQLite logging to obs_traces.db.
--traces CLI flag added. log_prompt flag works. All tests green. Proceed to Phase 4.`

---

## PHASE 4 — Guardrails

**Why this exists in production:**
Production RAG systems face two classes of problems: bad inputs and bad outputs.
Bad inputs include: users accidentally sending PII (SSN, email, credit card) in their query,
or users asking off-topic questions the system wasn't designed to answer.
Bad outputs include: the LLM hallucinating an answer when no relevant documents were found.
Guardrails catch these before they cause harm. We build three lightweight layers — no
8B guardrail LLM needed, all CPU-fast, all reusing components already loaded.

**New file:** `guardrails.py`
**New deps:** `presidio-analyzer presidio-anonymizer` (~50 MB, Microsoft's PII library)
→ add both to `requirements.txt`

### config.py additions
```python
GUARDRAILS_CONFIG = {
    "enabled":              True,
    "pii_detection":        True,   # redact PII found in user queries
    "topic_relevance":      True,   # block questions unrelated to indexed documents
    "topic_threshold":      0.25,   # cosine similarity cutoff — below this = off-topic
    "confidence_threshold": 0.50,   # reranker score cutoff — below this = low confidence warning
}
```

### guardrails.py — public interface
```python
from dataclasses import dataclass

@dataclass
class GuardrailResult:
    allowed: bool          # False = block the query entirely
    reason: str            # "" if clean; "off-topic", "low-confidence" etc. if flagged
    redacted_query: str    # query with PII replaced by type tags like <EMAIL_ADDRESS>

def check_input(
    query: str,
    embeddings,      # the already-loaded HuggingFaceEmbeddings instance (no extra RAM)
    vectorstore,     # the already-loaded ChromaDB instance (no extra RAM)
) -> GuardrailResult:
    """Run all input checks before the query reaches the retriever."""

def check_output(
    answer: str,
    top_score: float,   # reranker score of the best retrieved chunk
) -> GuardrailResult:
    """Run output checks after the LLM generates an answer."""
```

### Layer 1 — PII Detection (input check)

> NOVICE NOTE: PII = Personally Identifiable Information. SSNs, emails, phone numbers,
> credit card numbers. Users sometimes paste these accidentally. In a production system
> you don't want PII stored in your trace logs or sent to a third-party LLM API.
> We redact it before retrieval so it never touches the vector store or LLM prompt.

- Use `presidio_analyzer.AnalyzerEngine` to detect PII entity types in the query
- Use `presidio_anonymizer.AnonymizerEngine` to replace PII with type tags
- Example: `"my email is john@example.com"` → `"my email is <EMAIL_ADDRESS>"`
- **Do NOT block** — redact and continue. Blocking PII queries frustrates users.
- Log a WARNING via the `logging` module when PII is detected

### Layer 2 — Topic Relevance (input check)

> NOVICE NOTE: Your RAG system only knows what's in your indexed documents. If someone
> asks "what is the weather in Dallas?" and you've indexed your resume, the system has
> nothing useful to retrieve. Topic relevance check uses the embedding model (already
> loaded, zero extra RAM) to measure how similar the question is to your indexed content.
> Below a similarity threshold, it blocks the query with a clear message.

- Embed the query using the already-loaded `HuggingFaceEmbeddings` instance
- Run `vectorstore.similarity_search_with_score(query, k=1)` — just the top-1 result
- If the top similarity score < `topic_threshold` (0.25): block with `allowed=False, reason="off-topic"`
- If above threshold: pass through

### Layer 3 — Confidence Check (output check)

> NOVICE NOTE: Sometimes the retriever finds chunks, the reranker scores them, but the
> scores are all low — meaning even the best chunk isn't very relevant to the question.
> The LLM will still generate an answer, but it may be hallucinating. This check flags
> that case so the user knows to treat the answer skeptically. It doesn't block — it warns.

- If `top_score < confidence_threshold` (0.50): set `reason="low-confidence"`
- The answer is still shown — `allowed=True`
- Print: `⚠  Low confidence — answer may not be grounded in your documents.`

### tests/test_guardrails.py — TDD: write all tests first (Red), then implement
1. `test_clean_query_is_allowed` — no PII, on-topic query → `allowed=True, reason=""`
2. `test_pii_query_is_redacted` — query with email/SSN → `redacted_query` contains `<EMAIL_ADDRESS>`
3. `test_pii_redaction_does_not_block_query` — `allowed` is still `True` after PII redaction
4. `test_off_topic_query_is_blocked` — similarity below threshold → `allowed=False, reason="off-topic"`
5. `test_on_topic_query_is_allowed` — similarity above threshold → `allowed=True`
6. `test_low_confidence_output_flags_warning` — top_score below threshold → `reason="low-confidence"`
7. `test_high_confidence_output_is_clean` — top_score above threshold → `reason=""`
8. `test_disabled_flag_skips_all_checks` — when `enabled=False` → always `allowed=True, reason=""`

Mock `AnalyzerEngine`, `AnonymizerEngine`, and `vectorstore.similarity_search_with_score`
in all tests — never run real NLP inference in the test suite.

### rag_query.py changes
After loading `embeddings` and `vectorstore`, add input check in the query loop:
```python
from guardrails import check_input, check_output, GuardrailResult

# --- Input guardrail ---
guard_in = check_input(question, embeddings, vectorstore)
if not guard_in.allowed:
    print(f"\n[Guardrail] Blocked: {guard_in.reason}")
    continue                          # skip retrieval, reranking, and generation entirely
if guard_in.redacted_query != question:
    print("[Guardrail] PII detected and redacted from query")
    question = guard_in.redacted_query  # use sanitized version for all downstream steps
```
After generating the answer, add output check:
```python
# --- Output guardrail ---
guard_out = check_output(answer, top_score=scores[0] if scores else 0.0)
if guard_out.reason == "low-confidence":
    print("⚠  Low confidence — answer may not be grounded in your documents.")
```
Also: blocked queries should NOT be logged to `obs_traces.db` (skip the `log_trace` call).

### Smoke test
```bash
pytest tests/ -v
python rag_query.py --model nemotron

# Test 1 — normal question (no guardrail messages expected)
# > "What experience do I have in program management?"

# Test 2 — PII in query
# > "My SSN is 123-45-6789, what does my resume say about leadership?"
# Expected: [Guardrail] PII detected and redacted from query

# Test 3 — off-topic question
# > "What is the weather forecast for Dallas this weekend?"
# Expected: [Guardrail] Blocked: off-topic

# Test 4 — verify blocked queries NOT in trace log
python rag_query.py --traces
# Confirm: off-topic query from Test 3 does NOT appear in the trace table
```

### Handoff note — add to Handoff Notes Area when complete
`[DATE] — Phase 4 complete. guardrails.py built. PII redaction (presidio) + topic relevance
+ confidence threshold. Blocked queries excluded from obs_traces.db. All phases complete.
Full production-pattern local RAG running on laptop.`

---

## Handoff Notes Area

> NOVICE NOTE: This section is written by Claude Code at the end of each session.
> It tells the NEXT Claude Code session what was done, what state the project is in,
> and what to do next. This is how context is preserved across sessions — Claude Code
> has no memory between sessions, so this note IS the memory.
> Format: [DATE] — note

`[DATE] — Phase 1 complete. Baseline RAG built: ingest.py, rag_query.py, config.py,
test_ingest.py. Vulkan confirmed active. Real model paths set and verified. Proceed to Phase 2.`

`[2026-05-12] — Phase 2 complete. reranker.py built. cross-encoder/ms-marco-MiniLM-L-6-v2.
top_k raised to 10, top_n=3. enabled flag works. run_reranking() helper in rag_query.py.
Sources display shows reranker scores. 51 tests green. Proceed to Phase 3.`

`[2026-05-13] — Major refactor + Gradio UI (not a numbered phase, done between Phase 2 and 3).
pipeline.py created as shared logic layer: load_models(), query_pipeline(), build_prompt().
rag_query.py gutted to thin CLI wrapper (~50 lines) — CLI behavior identical to before.
app.py = Gradio 5.x UI at http://127.0.0.1:7860. Panels: answer, narration (plain-English
pipeline summary), sources (all top_k with Kept? col), context, diagnostic (timings/token
budget/model config/full prompt). STOP_TOKENS moved to config.py. run_reranking() removed
(absorbed into query_pipeline()). Gradio 5.50.0 required — 4.x incompatible with
huggingface_hub>=1.0. gr.Chatbot uses type="tuples". 108 tests green. Proceed to Phase 3.`

`[2026-05-13] — Phase 3 complete. observability.py built. SQLite logging to obs_traces.db. init_db(), log_trace(), get_traces(). OBSERVABILITY_CONFIG in config.py (enabled, db_path, log_prompt flags). log_trace() wired into both query_pipeline() and query_pipeline_stream() in pipeline.py — total_ms = sum of all timing components. init_db() called at startup in rag_query.py and app.py. --traces/--n CLI flags added. [logged · Nms] printed after each answer. Blocked queries never logged (guardrail check precedes pipeline call). 15 new tests. 123 tests green. Proceed to Phase 4.`

`[2026-05-13] — Phase 4 complete. guardrails.py built. GuardrailResult dataclass (allowed, reason, redacted_query). check_input(): Layer 1 PII redaction via presidio (AnalyzerEngine + AnonymizerEngine, fresh per call, en_core_web_sm, redact not block, logs WARNING) + Layer 2 topic relevance (similarity_search_with_relevance_scores, blocks if score < topic_threshold=0.25). check_output(): Layer 3 confidence warning (reason="low-confidence" if top_score < 0.50, skips if score is None). GUARDRAILS_CONFIG in config.py. Wired into rag_query.py — input check before query_pipeline(), output check after; blocked queries print [Guardrail] Blocked and skip pipeline + logging; PII redaction replaces question. presidio-analyzer, presidio-anonymizer, spacy added to requirements.txt; python -m spacy download en_core_web_sm required post-install. 15 new tests. 138 tests green. All four phases complete.`

`[2026-05-13] — Post-phase bug fixes and improvements. 156 tests green.
(1) Test isolation: test_pipeline.py was writing to real obs_traces.db on every pytest run — fixed by patching OBSERVABILITY_CONFIG to disabled in all pipeline tests.
(2) Guardrails tuning: topic_threshold raised 0.25→0.40 (weather queries were passing through because docs contained weather content). presidio now explicitly configured to use en_core_web_sm — without this it auto-downloads en_core_web_lg (400MB). scrub_pii_at_ingest set False by default — published books trigger false positives on names/locations; flag exists for genuine PII docs (tax returns, HR files).
(3) Embedding model: switched to BAAI/bge-small-en-v1.5 (better semantic accuracy than all-MiniLM-L6-v2). Correct HuggingFace repo ID requires BAAI/ prefix.
(4) Answer box: changed from gr.Textbox to gr.Markdown so LLM formatting (bold, headers, bullets) renders in the UI.
(5) Path context enrichment: enrich_documents() added to ingest.py. Runs AFTER split_documents() — critical ordering: prefix must be on chunks not pages or only the first chunk of each page gets it embedded. Each chunk gets [Context: Folder › Sub | Document: file.pdf | Page: N] prepended to page_content, plus path_context and folder_parts in metadata. Sources display updated in both CLI and Gradio UI to show breadcrumb (e.g. "Pepsico › VenusGeo-Consultants › W4_2024.pdf") instead of raw full path.
WATCH_DIRS: eBooks commented out — Business only. PENDING: chroma_db needs full re-ingest to pick up BAAI embeddings + path context prefix.`

<!-- Claude Code: append your handoff note here after completing each phase -->
