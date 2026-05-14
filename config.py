# config.py
#
# PURPOSE: Single source of truth for every setting in this project.
# Nothing is hard-coded in ingest.py or rag_query.py — they all read from here.
# To change a setting, change it ONLY in this file.

import os   # Python's built-in library for working with file paths and the operating system


# =============================================================================
# SECTION 1 — WHERE YOUR AI MODELS LIVE ON DISK
# =============================================================================

# The root folder where LM Studio stores all its downloaded models.
# The "r" before the string means "raw string" — tells Python not to treat
# backslashes as special characters (important on Windows paths).
_LMS = r"C:\Users\vedan\.lmstudio\models\lmstudio-community"

# A dictionary (lookup table) mapping a short nickname to the full file path
# of each model's .gguf file.  A .gguf file is a compressed AI model binary.
#
# os.path.join() glues folder names together with the correct separator for
# your operating system (backslash on Windows, forward-slash on Mac/Linux).
AVAILABLE_MODELS = {

    # "nemotron" is the nickname we use to select this model.
    # Dense 4B means it has 4 billion parameters packed tightly (no skipping).
    # Q4_K_M is the quantisation level — think of it as the "compression ratio".
    # Lower quality = smaller file = faster, less RAM.  Q4_K_M is a good balance.
    "nemotron": os.path.join(_LMS, "NVIDIA-Nemotron-3-Nano-4B-GGUF",
                             "NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf"),

    # Gemma is a Mixture-of-Experts (MoE) model.  MoE means only ~4B parameters
    # are active per token, but the full weight file is much larger (~27B total).
    # Good at following instructions precisely.
    "gemma":    os.path.join(_LMS, "gemma-4-E4B-it-GGUF",
                             "gemma-4-E4B-it-Q4_K_M.gguf"),

    # Qwen is a true 9B dense model — 9 billion parameters, all active.
    # Highest quality answers but also slowest and most RAM-hungry.
    "qwen":     os.path.join(_LMS, "Qwen3.5-9B-GGUF",
                             "Qwen3.5-9B-Q4_K_M.gguf"),
}

# Multimodal projector files allow the model to accept image input alongside text.
# We do NOT load these for our text-only RAG pipeline.
# They are listed here only so future vision/image RAG work can find them easily.
MMPROJ_PATHS = {
    "gemma": os.path.join(_LMS, "gemma-4-E4B-it-GGUF",
                          "mmproj-gemma-4-E4B-it-BF16.gguf"),
    "qwen":  os.path.join(_LMS, "Qwen3.5-9B-GGUF",
                          "mmproj-Qwen3.5-9B-BF16.gguf"),
    # nemotron has no mmproj because it is text-only by design
}


# =============================================================================
# SECTION 2 — WHICH MODEL TO USE BY DEFAULT
# =============================================================================

# This is the model that loads when you run  python rag_query.py  with no flags.
# Change this string to "gemma" or "qwen" to switch the default.
ACTIVE_MODEL = "qwen"

# Look up the full file path for the chosen model and store it in MODEL_PATH.
# AVAILABLE_MODELS["nemotron"] returns the path we set above.
MODEL_PATH = AVAILABLE_MODELS[ACTIVE_MODEL]


# =============================================================================
# SECTION 3 — GPU LAYER SETTINGS (Vulkan / Intel Iris Plus iGPU)
# =============================================================================
#
# Your Intel Iris Plus is a UMA (Unified Memory Architecture) GPU — it shares
# system RAM with the CPU rather than having its own dedicated VRAM.
#
# llama.cpp can offload some model "layers" to the GPU to speed up the initial
# prompt processing (called prefill).  Token generation (the actual word-by-word
# output) stays on the CPU regardless.
#
# n_gpu_layers = 0  → everything on CPU, Vulkan acceleration wasted
# n_gpu_layers = 99 → tries to push everything to GPU, exhausts shared RAM → crash
# The right answer is partial offload tuned per model size:

GPU_LAYERS_PER_MODEL = {
    "nemotron": 10,   # 2.64 GB model, lightest — can afford more GPU layers
    "gemma":     8,   # 4.97 GB on disk but MoE loads more into RAM — be conservative
    "qwen":      8,   # 5.24 GB dense model, heaviest — conservative to avoid OOM
}


# =============================================================================
# SECTION 4 — LLM RUNTIME SETTINGS
# =============================================================================

LLM_CONFIG = {
    # n_ctx: the maximum number of tokens (roughly, words) the model can "see"
    # at once — including your question, the retrieved document chunks, and its
    # own answer so far.  4096 is safe for 12 GB RAM.  Drop to 2048 if you get
    # out-of-memory errors.
    "n_ctx": 4096,

    # n_threads: how many CPU cores to use for inference.
    # Your i7 has 8 logical cores.  We leave 2 free for Windows and background
    # tasks so the system stays responsive while the model is running.
    "n_threads": 6,

    # Look up the correct GPU layer count for whichever model is active.
    "n_gpu_layers": GPU_LAYERS_PER_MODEL[ACTIVE_MODEL],

    # temperature controls how "creative" vs "factual" the output is.
    # 0.0 = always picks the most probable next word (deterministic, robotic).
    # 1.0 = very creative, sometimes makes things up.
    # 0.1 is intentionally low here — we want factual RAG answers, not creativity.
    "temperature": 0.1,

    # max_tokens: the model stops generating after this many tokens even if it
    # hasn't finished its thought.  512 tokens ≈ ~380 words — enough for a
    # thorough answer without running forever.
    "max_tokens": 512,

    # verbose: when True, llama.cpp prints detailed startup logs including the
    # critical Vulkan detection line:
    #   ggml_vulkan: Using Intel(R) Iris(R) ... | uma: 1 | fp16: 1
    # Set to True temporarily if you want to verify GPU acceleration is active.
    "verbose": False,
}


# =============================================================================
# SECTION 5 — RETRIEVAL SETTINGS
# =============================================================================

RETRIEVAL_CONFIG = {
    # chunk_size: when we ingest a document, we break it into pieces this many
    # characters long.  1000 chars ≈ ~170 words, roughly 2-3 paragraphs.
    # At 500 chars the LLM only received ~300 tokens of context despite a 3,300-token
    # budget — each chunk was too small to hold a complete fact or table row.
    # 1000 chars gives each chunk enough surrounding context to be self-contained.
    "chunk_size": 1000,

    # chunk_overlap: adjacent chunks share this many characters at their boundary.
    # Raised from 50→150 to match the larger chunk size — prevents a key sentence
    # that falls near a boundary from being split out of both chunks.
    "chunk_overlap": 150,

    # top_k: how many chunks to retrieve from ChromaDB for each question.
    # Raised to 15 to give the reranker a wider candidate pool now that individual
    # chunks are larger (fewer total chunks in the index after re-ingest).
    # The reranker then keeps only RERANKER_CONFIG["top_n"] for the LLM.
    "top_k": 15,
}


# =============================================================================
# SECTION 6 — FILE PATHS AND OPERATIONAL SETTINGS
# =============================================================================

# The original single docs folder.  Kept so old code and tests don't break.
# New code uses WATCH_DIRS (below) instead.
DOCS_DIR = "./docs"

# Where ChromaDB stores its vector database on disk.
# ChromaDB is the database that holds the numerical "embeddings" of all your
# document chunks — these are what make similarity search possible.
CHROMA_DIR = "./chroma_db"

# Where the test files live.
TESTS_DIR = "./tests"

# The name of the sentence-embedding model downloaded from HuggingFace.
# "all-MiniLM-L6-v2" is a small (~22 MB), fast model that converts text into
# a list of 384 numbers (a "vector") that captures the meaning of the text.
# Two passages about the same topic will have similar vectors — that's how
# ChromaDB finds relevant chunks when you ask a question.
# Another good option is "bge-small-en-v1.5", which is slightly larger and more accurate but slower.
# EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_MODEL = "BAAI/bge-small-en-v1.5" 

# Path to the ingest log file.  Written (and overwritten) every time you run
# ingest.py so you can see exactly which files were indexed, skipped, or failed.
INGEST_LOG = "./ingest.log"

# ChromaDB rejects a single write call that contains more than 5461 documents.
# We split our chunks into batches of this size to stay safely under that limit.
INGEST_BATCH_SIZE = 500


# =============================================================================
# SECTION 6b — RERANKER SETTINGS (Phase 2)
# =============================================================================
#
# Two-stage retrieval: vector search (fast, approximate) fetches top_k=10 chunks;
# the cross-encoder reranker (slow, accurate) scores each (query, chunk) pair
# together and keeps only the best top_n for the LLM prompt.
#
# Disabling the reranker (enabled=False) reverts to pure vector search — useful
# for A/B comparison to feel how much reranking improves answer quality.

RERANKER_CONFIG = {
    # The cross-encoder model downloaded from HuggingFace (~90 MB, CPU-fast).
    # Cross-encoders read query + chunk together, producing a precise relevance score.
    # All-MiniLM-L6-v2 is a good speed/accuracy balance for local use.
    "model":   "cross-encoder/ms-marco-MiniLM-L-6-v2",

    # How many chunks to pass to the LLM after reranking.
    # Raised from 3→5: 5 × 1000-char chunks ≈ 1,250 tokens — still well within
    # the 3,300-token context headroom and a 4× increase over the old 300-token budget.
    "top_n":   5,

    # Set False to bypass reranking entirely (falls back to raw vector search order).
    # Useful for A/B quality comparison.
    "enabled": True,
}


# =============================================================================
# SECTION 7 — DIRECTORIES TO INDEX
# =============================================================================
#
# List every parent folder you want the RAG system to know about.
# ingest.py will walk each folder recursively — every sub-folder is included.
# Supported file types: .pdf, .txt, .docx
#
# After adding a new folder OR dropping new files into an existing folder,
# just re-run:   python ingest.py
# Only files not already in ChromaDB will be processed — existing ones are skipped.

WATCH_DIRS = [
    # Add or remove paths here.  Use raw strings (r"...") for Windows paths
    # so backslashes are treated literally.
    # r"D:\My Documents\Reports",    ← example, commented out
#    r"C:\Users\vedan\Documents\eBooks",
    r"C:\Users\vedan\Documents\Business",
    r"C:\Users\vedan\Documents\Career\Accscient",
    r"C:\Users\vedan\Documents\Career\Jobs-Applied-2026",
    r"C:\Users\vedan\Documents\Certifications\AWS",
    r"C:\Users\vedan\Documents\Certifications\Azure",
    r"C:\Users\vedan\Documents\Certifications\YogaBharati"
]


# =============================================================================
# SECTION 8 — CONVERSATION MEMORY
# =============================================================================

# How many previous question-answer pairs to include in each new prompt.
# Setting this to 2 means the model can "remember" the last 2 exchanges,
# which lets you ask follow-up questions like "what about X?" or "expand on that".
# Higher values use more of your n_ctx token budget per query.
HISTORY_TURNS = 2


# =============================================================================
# SECTION 9 — MODEL-SPECIFIC STOP TOKENS
# =============================================================================
#
# These strings tell llama.cpp to stop generating the moment a new speaker
# turn begins.  Without them the model would keep writing indefinitely,
# eventually inventing what the user would say next.
#
# Each model was trained with a different chat format, so the stop tokens
# are different for each.  They match the opening tags used in build_prompt().

STOP_TOKENS = {
    # Gemma: stop on any new turn boundary (user or model side)
    "gemma":    ["<end_of_turn>", "<start_of_turn>"],

    # Qwen: stop on turn boundaries; <think> is a fallback guard in case
    # the model ignores the /no_think + prefill suppression in build_prompt().
    "qwen":     ["<|im_end|>", "<|im_start|>", "<think>"],

    # Nemotron: stop when any new speaker block begins
    "nemotron": ["<extra_id_1>", "<extra_id_0>"],
}


# =============================================================================
# SECTION 10 — OBSERVABILITY SETTINGS (Phase 3)
# =============================================================================
#
# Every query is logged to a local SQLite database so you can retrospectively
# debug bad answers: which chunks were retrieved, what score they got, what
# prompt was sent, and how long generation took.
#
# This is the same pattern as LangSmith / Arize in production — just offline.

# =============================================================================
# SECTION 11 — GUARDRAILS SETTINGS (Phase 4)
# =============================================================================
#
# Three lightweight safety layers that run on every query:
#
#   Layer 1 (input)  — PII detection: redact SSNs, emails, phone numbers, etc.
#                      from the query before it reaches retrieval or the LLM.
#                      Uses Microsoft Presidio (local, no cloud).
#
#   Layer 2 (input)  — Topic relevance: embed the query and compare it to your
#                      indexed documents. If similarity is too low, the question
#                      is off-topic and there's nothing useful to retrieve.
#
#   Layer 3 (output) — Confidence threshold: if the reranker's top score is low,
#                      the LLM may be hallucinating. Warn the user instead of
#                      silently returning a low-confidence answer.

GUARDRAILS_CONFIG = {
    # Master switch — set False to bypass all three layers.
    "enabled":              True,

    # Layer 1: redact PII from queries (emails, SSNs, phone numbers, etc.)
    # Redaction replaces PII with type tags like <EMAIL_ADDRESS>.
    # Does NOT block the query — the redacted version is passed through.
    "pii_detection":        True,

    # Layer 2: block queries whose topic is too far from indexed content.
    # Uses cosine similarity between the query embedding and the nearest document.
    "topic_relevance":      True,

    # Minimum relevance score to allow a query through.
    # 0.0 = everything passes; 1.0 = only exact matches pass.
    # 0.40 blocks clearly off-topic questions while allowing on-topic queries through.
    # Raise further (toward 0.50) if off-topic questions still slip through.
    "topic_threshold":      0.40,

    # Layer 3: warn when the LLM's source material is weak.
    # Reranker scores above this threshold are considered well-grounded.
    # Below it, the answer may not be anchored in your documents.
    "confidence_threshold": 0.50,

    # Ingest-time PII scrubbing: redact PII from document page_content before
    # chunking and embedding, so PII never enters the vector store.
    # WARNING: leave False for published books / eBooks — presidio will flag
    # names, addresses, and biographical details as PII and corrupt the content.
    # Set True only when indexing documents that genuinely contain sensitive PII:
    # personal tax returns, HR records, medical notes, etc.
    # Requires a full re-ingest (delete chroma_db/ then run ingest.py) to apply.
    "scrub_pii_at_ingest":  False,
}


OBSERVABILITY_CONFIG = {
    # Set False to disable all logging (no writes to obs_traces.db).
    "enabled":    True,

    # Path to the SQLite trace database.  Auto-created on first query.
    # Never commit this file — it contains your query history.
    "db_path":    "./obs_traces.db",

    # Set False to skip storing the full prompt string in the database.
    # Useful if prompts are large and disk space is a concern.
    # When False, the prompt column is stored as NULL.
    "log_prompt": True,
}
