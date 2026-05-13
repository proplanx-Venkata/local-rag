# rag_query.py
#
# PURPOSE: This is the "ask questions" half of the RAG system.
#
# After ingest.py has built the ChromaDB vector database, THIS script is what
# you actually talk to.  It works in four steps every time you type a question:
#
#   Step 1 — EMBED YOUR QUESTION:
#       Your question is converted into a 384-number vector (same embedding
#       model used during ingest) so it can be compared to stored document vectors.
#
#   Step 2 — RETRIEVE relevant chunks:
#       ChromaDB finds the top-K stored chunks whose vectors are closest to
#       your question vector.  "Closest" = most similar in meaning.
#
#   Step 3 — BUILD a prompt:
#       Your question + the retrieved chunks + any prior conversation turns
#       are assembled into a single text string formatted for the specific model.
#
#   Step 4 — GENERATE an answer:
#       That text string is fed to the local LLM (.gguf model via llama.cpp).
#       The model reads the provided context and writes an answer.
#
# USAGE:
#   python rag_query.py                    # uses whichever model is set in config.py
#   python rag_query.py --model qwen       # override to Qwen3.5-9B
#   python rag_query.py --model nemotron   # override to Nemotron 4B
#   python rag_query.py --model gemma      # override to Gemma 4B


# =============================================================================
# IMPORTS
# =============================================================================

# argparse: Python's built-in library for reading command-line arguments.
# When you type "python rag_query.py --model qwen", argparse parses "--model qwen"
# and makes it available to the script as args.model = "qwen".
import argparse

# sys: Python's built-in library for interacting with the Python interpreter itself.
# We use sys.exit(1) to stop the program with an error code when something goes wrong.
# Exit code 1 conventionally means "failed"; exit code 0 means "success".
import sys

# Import all the settings we need from config.py (our single source of truth).
# Each name imported here is defined and documented in config.py.
#   MODEL_PATH     — full file path to the active model's .gguf file
#   LLM_CONFIG     — dictionary with n_ctx, n_threads, n_gpu_layers, temperature, max_tokens, verbose
#   RETRIEVAL_CONFIG — dictionary with chunk_size, chunk_overlap, top_k
#   CHROMA_DIR     — folder path where ChromaDB stores its data on disk
#   EMBED_MODEL    — name of the sentence-transformer model ("all-MiniLM-L6-v2")
#   ACTIVE_MODEL   — short key for the default model, e.g. "nemotron"
#   AVAILABLE_MODELS — dict mapping short keys ("nemotron", "gemma", "qwen") to .gguf paths
#   HISTORY_TURNS  — how many prior question-answer pairs to include in each prompt
from config import (
    MODEL_PATH, LLM_CONFIG, RETRIEVAL_CONFIG, RERANKER_CONFIG,
    CHROMA_DIR, EMBED_MODEL, ACTIVE_MODEL, AVAILABLE_MODELS, HISTORY_TURNS
)
from reranker import rerank, warm_up

# Chroma: the LangChain wrapper around ChromaDB.
# It provides a Python object that makes it easy to query the vector database
# using the same interface as other vector stores LangChain supports.
from langchain_chroma import Chroma

# HuggingFaceEmbeddings: loads the sentence-transformer model from HuggingFace
# (downloaded once to your local machine, then cached).
# This is what converts text → 384-number vectors, both during ingest AND at query time.
# The query embedding MUST use the same model as the ingest embeddings, otherwise
# the vectors are in different "languages" and similarity search breaks completely.
from langchain_huggingface import HuggingFaceEmbeddings


# =============================================================================
# SECTION 0 — RERANKING HELPER
# =============================================================================

def run_reranking(question: str, docs: list) -> tuple[list, list]:
    """
    Apply the cross-encoder reranker if enabled, otherwise pass docs through.

    Returns:
        (docs, scores) — docs trimmed to top_n; scores is [] when reranker is off.
    """
    if RERANKER_CONFIG["enabled"]:
        ranked = rerank(question, docs, top_n=RERANKER_CONFIG["top_n"])
        return [doc for doc, _ in ranked], [float(s) for _, s in ranked]
    return docs, []


# =============================================================================
# SECTION 1 — PROMPT TEMPLATES
# =============================================================================
#
# Every AI model was trained with a specific "chat format" — a particular pattern
# of special tags that separate the user's message from the model's reply.
# If you use the wrong format for a model, it either ignores the tags or produces
# garbled output, because it doesn't recognise the structure.
#
# Think of it like email subject-line conventions: there's nothing technically
# stopping you from writing "RE:" on a new email, but it misleads the reader.
# Wrong chat tags mislead the model about who is speaking.
#
# The three formats used here:
#   Gemma  :  <start_of_turn>user  ...  <end_of_turn>  <start_of_turn>model  ...
#   Qwen   :  <|im_start|>system  ...  <|im_end|>  <|im_start|>user  ...
#   Nemotron:  <extra_id_0>System  ...  <extra_id_1>User  ...  <extra_id_1>Assistant

def build_prompt(
    model_key: str,       # short nickname: "gemma", "qwen", or "nemotron"
    context: str,         # the retrieved document chunks joined into one string
    question: str,        # what the user just typed
    history: list | None = None,  # list of (question, answer) tuples from earlier turns
) -> str:
    """
    Assemble a ready-to-send prompt string for the given model.

    Parameters:
        model_key  — which model format to use (checked with .lower() so case doesn't matter)
        context    — the text chunks retrieved from ChromaDB, separated by "---"
        question   — the user's current question
        history    — optional list of prior (question, answer) pairs for multi-turn memory

    Returns:
        A single string containing the full prompt, correctly formatted for the model.
    """

    # (history or []) handles the case where history=None — treats it the same as an empty list.
    # [-HISTORY_TURNS:] is Python slice notation for "keep only the last N items".
    # If HISTORY_TURNS=2 and history has 5 pairs, we keep only the 2 most recent ones.
    # Older history is dropped to avoid overflowing the model's context window (n_ctx limit).
    history = (history or [])[-HISTORY_TURNS:]

    # -------------------------------------------------------------------------
    # GEMMA FORMAT
    # -------------------------------------------------------------------------
    # Gemma uses alternating <start_of_turn> / <end_of_turn> blocks.
    # "user" blocks contain what the human said; "model" blocks contain the AI reply.
    # The final prompt ends with <start_of_turn>model\n (no closing tag) — this is
    # intentional.  It tells the model "it's your turn to speak now."

    if "gemma" in model_key.lower():

        # Build the conversation history block first (may be empty string if no history).
        hist_block = ""
        for q, a in history:
            # For each prior turn, add both the user's question and the model's answer
            # in Gemma's format.  Both turns are "closed" because they're in the past.
            hist_block += f"<start_of_turn>user\n{q}<end_of_turn>\n<start_of_turn>model\n{a}<end_of_turn>\n"

        # Now build the full prompt by concatenating:
        #   1. The history block (empty string if no history — that's fine)
        #   2. The current user turn with instructions + context + question
        #   3. The open model tag (no closing tag — model fills this in)
        return (
            hist_block
            + "<start_of_turn>user\n"
              "Use ONLY the context below to answer. "
              "If the answer is not in the context, say 'I don't have that information in the provided documents.'\n\n"
              f"CONTEXT:\n{context}\n\n"
              f"QUESTION: {question}<end_of_turn>\n"
              "<start_of_turn>model\n"
        )

    # -------------------------------------------------------------------------
    # QWEN FORMAT
    # -------------------------------------------------------------------------
    # Qwen uses OpenAI-style "im_start" / "im_end" tags (im = "instant message").
    # It adds an explicit <|im_start|>system block at the very beginning — a
    # standing instruction to the model about its persona and task.
    # This format is also used by many other chat models (Mistral, Llama 3, etc.).

    elif "qwen" in model_key.lower():

        # Build conversation history in Qwen format.
        hist_block = ""
        for q, a in history:
            hist_block += f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n"

        return (
            # System block: tells the model its role before any conversation starts.
            "<|im_start|>system\n"
            "You are a helpful assistant. Answer using ONLY the provided context. "
            "If the answer is not in the context, say so clearly.<|im_end|>\n"
            # History of prior turns (empty string if this is the first question).
            + hist_block
            # Current user question with context injected.
            + "<|im_start|>user\n"
              f"CONTEXT:\n{context}\n\n"
              f"QUESTION: {question} /no_think<|im_end|>\n"
            # Pre-fill an empty <think> block so Qwen3 treats thinking as done.
            # /no_think is the soft switch; the empty block is the hard prefill —
            # both are needed for raw llama-cpp completion mode.
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    # -------------------------------------------------------------------------
    # NEMOTRON (and any other / unknown model) FORMAT
    # -------------------------------------------------------------------------
    # Nemotron uses NVIDIA's custom format with <extra_id_N> sentinel tokens.
    # <extra_id_0> marks the system block; <extra_id_1> marks each speaker turn.
    # This is also used as the fallback for any model not matched above.

    else:
        # Build conversation history in Nemotron format.
        hist_block = ""
        for q, a in history:
            hist_block += f"<extra_id_1>User\n{q}\n<extra_id_1>Assistant\n{a}\n"

        return (
            # System instruction block.
            "<extra_id_0>System\n"
            "Answer using ONLY the context provided. "
            "If the answer is not in the context, say 'I don't have that information in the provided documents.'\n"
            # Prior conversation turns.
            + hist_block
            # Current user turn with context and question.
            + "<extra_id_1>User\n"
              f"CONTEXT:\n{context}\n\n"
              f"QUESTION: {question}\n"
            # Open assistant tag — model fills this in.
            "<extra_id_1>Assistant\n"
        )


# =============================================================================
# SECTION 2 — STOP TOKENS
# =============================================================================
#
# When the LLM generates text, it doesn't automatically know when to stop.
# Without stop tokens it would keep generating until it hit max_tokens.
# We tell llama.cpp: "stop the moment you see one of these strings."
#
# The stop tokens here are the opening tags for a NEW speaker turn.
# When the model starts generating the next user turn (because it's predicting
# what the human would say next), that's our signal that the answer is complete.
#
# Example: model writes "... the answer is Paris. <end_of_turn>" — we stop there.
# Without this, the model might continue: "<start_of_turn>user\nThat's great, ..."

STOP_TOKENS = {
    # Gemma: stop when it starts a new turn (either direction)
    "gemma":    ["<end_of_turn>", "<start_of_turn>"],

    # Qwen: stop on turn boundaries; also stop on <think> as a fallback guard
    # in case the model ignores the /no_think + prefill suppression.
    "qwen":     ["<|im_end|>", "<|im_start|>", "<think>"],

    # Nemotron: stop when it starts any new speaker block
    "nemotron": ["<extra_id_1>", "<extra_id_0>"],
}


# =============================================================================
# SECTION 3 — MAIN FUNCTION
# =============================================================================
#
# main() is the function that runs the entire query loop.
# It is called once when you run "python rag_query.py".
# It loads everything into RAM once, then keeps looping, reading your questions
# and printing answers, until you type "quit".

def main():

    # -------------------------------------------------------------------------
    # PARSE COMMAND-LINE ARGUMENTS
    # -------------------------------------------------------------------------

    # Create an ArgumentParser — this is the object that knows how to read
    # the words you type after "python rag_query.py" on the command line.
    # description= is what shows up if someone runs: python rag_query.py --help
    parser = argparse.ArgumentParser(description="Local RAG with llama.cpp")

    # Add the --model flag as an optional argument.
    # choices=  limits valid values to the keys in AVAILABLE_MODELS (nemotron, gemma, qwen).
    # default=None means "if the user doesn't specify --model, set args.model to None".
    # help=     is the help text shown by --help.
    parser.add_argument(
        "--model",
        choices=list(AVAILABLE_MODELS.keys()),
        default=None,
        help="Model to use: gemma | nemotron | qwen (default: from config.py)"
    )

    # Actually parse sys.argv (the list of words the user typed).
    # After this line, args.model is either a string like "qwen" or None.
    args = parser.parse_args()

    # Decide which model to use:
    # If --model was given, use that; otherwise fall back to ACTIVE_MODEL from config.py.
    # "or" in Python returns the right side when the left side is falsy (None is falsy).
    model_key  = args.model or ACTIVE_MODEL

    # Look up the full file path for this model using the dictionary in config.py.
    # e.g. AVAILABLE_MODELS["nemotron"] → "C:\Users\vedan\.lmstudio\models\...\..gguf"
    model_path = AVAILABLE_MODELS[model_key]

    # -------------------------------------------------------------------------
    # PRINT STARTUP BANNER
    # -------------------------------------------------------------------------
    # "=" * 60 creates a string of 60 "=" characters — a visual divider line.
    # This banner helps you confirm at a glance which model and settings are active.

    print("\n" + "=" * 60)
    print("   Local RAG System — llama.cpp / ChromaDB")
    print("=" * 60)
    print(f"  Model   : {model_key}")          # e.g. "nemotron"
    print(f"  Path    : {model_path}")          # full .gguf path
    print(f"  Embed   : {EMBED_MODEL}")         # "all-MiniLM-L6-v2"
    print(f"  Context : {LLM_CONFIG['n_ctx']} tokens")    # 4096
    print(f"  Threads : {LLM_CONFIG['n_threads']}")        # 6
    print("=" * 60 + "\n")

    # -------------------------------------------------------------------------
    # STEP 1 — LOAD THE EMBEDDING MODEL
    # -------------------------------------------------------------------------
    # The embedding model turns text into vectors.  We need it here so that
    # when you type a question, we can convert your question into a vector and
    # compare it to the stored document vectors in ChromaDB.
    #
    # CRITICAL: This MUST be the same model used in ingest.py.
    # Different embedding models produce vectors in different "spaces" —
    # they are not comparable.  Using a different model here would mean your
    # question vector has nothing in common with the stored document vectors,
    # and similarity search would return garbage.

    if RERANKER_CONFIG["enabled"]:
        print("Loading reranker ...")
        warm_up()
        print(f"  Reranker ready: {RERANKER_CONFIG['model']}\n")

    print("Loading embedding model ...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,          # "all-MiniLM-L6-v2"
        model_kwargs={"device": "cpu"},  # run on CPU (we have no CUDA GPU)
    )

    # -------------------------------------------------------------------------
    # STEP 2 — LOAD THE VECTOR STORE (ChromaDB)
    # -------------------------------------------------------------------------
    # Connect to the ChromaDB database that ingest.py built on disk.
    # We wrap it in a try/except block because if the database doesn't exist yet
    # (the user hasn't run ingest.py), we want a clear error message instead of
    # a confusing Python traceback.

    print("Loading vector store ...")
    try:
        # Open the existing ChromaDB database from disk.
        # persist_directory= tells Chroma where the database folder is.
        # embedding_function= tells Chroma how to embed new queries at search time.
        vectorstore = Chroma(
            persist_directory=CHROMA_DIR,         # "./chroma_db"
            embedding_function=embeddings,
        )

        # Create a "retriever" object from the vector store.
        # A retriever is a simple interface: you call retriever.invoke("your question")
        # and it returns the top-K most similar document chunks.
        # search_kwargs={"k": ...} sets how many chunks to return (top_k from config.py).
        retriever = vectorstore.as_retriever(
            search_kwargs={"k": RETRIEVAL_CONFIG["top_k"]}  # e.g. 6 chunks
        )

        # Count how many vectors are stored in the database — just for display.
        # vectorstore._collection is the raw ChromaDB collection object underneath LangChain.
        # .count() returns the total number of stored vectors (one per chunk).
        count = vectorstore._collection.count()
        print(f"  {count} vectors loaded from ChromaDB\n")

    except Exception as e:
        # If anything goes wrong (database missing, corrupted, wrong format),
        # print a helpful error message and exit cleanly.
        # sys.exit(1) terminates the Python process with exit code 1 (= error).
        print(f"\nERROR loading vector store: {e}")
        print("Have you run 'python ingest.py' first?")
        sys.exit(1)

    # -------------------------------------------------------------------------
    # STEP 3 — LOAD THE LARGE LANGUAGE MODEL (LLM)
    # -------------------------------------------------------------------------
    # This is the most RAM-intensive step.  The .gguf model file is loaded from
    # disk into RAM (and partially into GPU shared memory if n_gpu_layers > 0).
    # This takes 20–60 seconds on first load.  Subsequent questions are faster
    # because the model stays in RAM for the entire session.
    #
    # NOTE: "from llama_cpp import Llama" is intentionally placed HERE inside
    # main() rather than at the top of the file.  This means tests (pytest) can
    # import build_prompt without triggering a llama_cpp import, which would fail
    # if llama_cpp isn't installed in the test environment.

    from llama_cpp import Llama   # imported here to avoid breaking tests

    print(f"Loading LLM (may take 20–60s on first load) ...")
    try:
        # Create a Llama object — this loads the model file and allocates memory.
        # All settings come from LLM_CONFIG in config.py so nothing is hardcoded here.
        llm = Llama(
            model_path=model_path,                        # full path to .gguf file
            n_ctx=LLM_CONFIG["n_ctx"],                    # max tokens the model can see (4096)
            n_threads=LLM_CONFIG["n_threads"],            # CPU threads to use (6)
            n_gpu_layers=LLM_CONFIG["n_gpu_layers"],      # layers to offload to GPU (10 for nemotron)
            verbose=LLM_CONFIG["verbose"],                # if True, prints Vulkan detection line
        )
    except Exception as e:
        print(f"\nERROR loading model: {e}")
        print(f"Check that the model file exists at: {model_path}")
        sys.exit(1)

    print("  LLM ready!\n")
    print("Type your question and press Enter.")
    print("Commands: 'sources' to toggle source display | 'quit' to exit")
    print("-" * 60)

    # -------------------------------------------------------------------------
    # STEP 4 — INTERACTIVE QUESTION-ANSWER LOOP
    # -------------------------------------------------------------------------
    # Everything above runs once at startup.  Everything below runs in a loop —
    # once per question you ask.  The loop only breaks when you type "quit".

    # show_sources controls whether we print which files the answer came from.
    # Starts as True; you can toggle it by typing "sources".
    show_sources = True

    # history stores (question, answer) pairs from this session.
    # It starts empty.  After each successful answer, the new pair is appended.
    # The build_prompt function trims this to the last HISTORY_TURNS pairs
    # so the model can "remember" recent context without blowing the n_ctx budget.
    history: list = []

    # "while True" is an infinite loop — it runs forever until we explicitly break.
    while True:

        # ----------------------------------------------------------------
        # READ THE USER'S INPUT
        # ----------------------------------------------------------------
        try:
            # input() pauses and waits for the user to type something and press Enter.
            # .strip() removes leading/trailing whitespace (spaces, tabs, newlines).
            question = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            # KeyboardInterrupt happens when the user presses Ctrl+C.
            # EOFError happens when the input stream is closed (e.g. piped input finishes).
            # In both cases, exit gracefully instead of printing a scary traceback.
            print("\nGoodbye!")
            break   # exit the while loop

        # Skip blank input — user just pressed Enter with nothing typed.
        if not question:
            continue   # go back to the top of the while loop

        # ----------------------------------------------------------------
        # HANDLE SPECIAL COMMANDS
        # ----------------------------------------------------------------

        # "quit", "exit", or "q" — exit the program cleanly.
        if question.lower() in ("quit", "exit", "q"):
            # .lower() converts to lowercase so "Quit" and "QUIT" also work.
            print("Goodbye!")
            break

        # "sources" — toggle whether source file names are displayed after each answer.
        if question.lower() == "sources":
            # "not show_sources" flips the boolean: True → False, False → True.
            show_sources = not show_sources
            print(f"  Source display: {'ON' if show_sources else 'OFF'}")
            continue   # don't try to answer "sources" as a question

        # ----------------------------------------------------------------
        # STEP A — RETRIEVE RELEVANT CHUNKS FROM CHROMADB
        # ----------------------------------------------------------------
        # retriever.invoke(question) does two things internally:
        #   1. Embeds the question text using the HuggingFace embedding model.
        #   2. Searches ChromaDB for the top_k most similar stored chunk vectors.
        # Returns a list of LangChain Document objects, each with .page_content and .metadata.

        docs = retriever.invoke(question)

        # If the database is empty or no similar chunks were found, say so and skip.
        if not docs:
            print("\nAssistant: No relevant documents found for that question.")
            continue

        # Rerank: narrow top_k=10 candidates down to top_n=3 using the cross-encoder.
        docs, scores = run_reranking(question, docs)

        # Join surviving chunks into one context string for the prompt.
        context = "\n\n---\n\n".join([d.page_content for d in docs])

        # ----------------------------------------------------------------
        # STEP B — DISPLAY SOURCE FILES (if show_sources is True)
        # ----------------------------------------------------------------
        # We show which files the answer is coming from so you can verify it.
        # top_k=6 means up to 6 chunks, but they might all come from the same
        # 2 or 3 files — so we deduplicate by (filename, page number).

        if show_sources:
            label = "Sources — reranked" if RERANKER_CONFIG["enabled"] and scores else "Retrieved sources"
            print(f"\n[{label}]")

            seen = set()
            display_num = 1

            for doc_idx, doc in enumerate(docs):
                src  = doc.metadata.get("source", "unknown")
                page = doc.metadata.get("page", "")
                key  = (src, page)

                if key in seen:
                    continue
                seen.add(key)

                page_str  = f" (page {int(page)+1})" if page != "" else ""
                score_str = f"  score: {scores[doc_idx]:.2f}" if scores and doc_idx < len(scores) else ""

                print(f"  {display_num}. {src}{page_str}{score_str}")
                display_num += 1

        # ----------------------------------------------------------------
        # STEP C — BUILD THE PROMPT
        # ----------------------------------------------------------------
        # Assemble the full prompt text using the correct format for this model.
        # We pass: model key (for format selection), context (retrieved chunks),
        # question (what the user just asked), and history (prior conversation turns).

        prompt = build_prompt(model_key, context, question, history=history)

        # Look up the stop tokens for this model.
        # .get(model_key, []) returns [] if model_key isn't in STOP_TOKENS — safe default.
        stop = STOP_TOKENS.get(model_key, [])

        # ----------------------------------------------------------------
        # STEP D — GENERATE THE ANSWER
        # ----------------------------------------------------------------
        # Feed the prompt to the LLM and stream the answer to the terminal.
        # print("...", end="", flush=True) prints without a newline at the end
        # (end="" suppresses the default "\n") and flushes the output buffer
        # immediately (flush=True) so the text appears right away.

        print("\nAssistant: ", end="", flush=True)
        try:
            # Call the LLM with the prompt and settings.
            # llm() returns a dictionary (not a generator) — the full response at once.
            # max_tokens — stop generating after this many tokens (512 ≈ ~380 words)
            # temperature — how creative vs factual (0.1 = very factual)
            # stop       — list of strings that trigger early stopping
            # echo=False — do NOT repeat the prompt in the output; only return the new text
            response = llm(
                prompt,
                max_tokens=LLM_CONFIG["max_tokens"],
                temperature=LLM_CONFIG["temperature"],
                stop=stop,
                echo=False,
            )

            # The response dictionary has a "choices" list.  Each "choice" is one
            # possible completion.  We always use the first (and only) choice [0].
            # Within that, "text" is the generated answer string.
            # .strip() removes any leading/trailing whitespace the model may have added.
            answer = response["choices"][0]["text"].strip()

            # Print the answer.  Because we already printed "Assistant: " above
            # with end="", this answer text appears on the same line.
            print(answer)

            # Save this (question, answer) pair to history so future prompts can
            # include it as context.  The list grows by one tuple each turn.
            # build_prompt automatically trims to the last HISTORY_TURNS pairs.
            history.append((question, answer))

        except Exception as e:
            # If the LLM crashes mid-generation (e.g. OOM), print the error
            # but do NOT crash the entire program — the user can ask another question.
            print(f"\nError during generation: {e}")

        # Print a visual separator between turns for readability.
        print("-" * 60)


# =============================================================================
# ENTRY POINT
# =============================================================================
#
# Python's module system: every .py file is a "module" that can be imported
# by other files.  When you DO import this file (e.g. "from rag_query import
# build_prompt" in tests), the lines at the top level run immediately —
# but we don't want main() to run automatically during an import.
#
# The special variable __name__ is set to "__main__" ONLY when Python is
# running this file directly (e.g. "python rag_query.py").
# When this file is imported, __name__ is set to "rag_query" instead.
#
# So this guard means: "only call main() if this script was run directly,
# not if it was imported."  This is why the test suite can import build_prompt
# without accidentally starting the interactive query loop.

if __name__ == "__main__":
    main()
