"""
export_qa.py
------------
A standalone script that reads every real query + answer from the SQLite
trace database (obs_traces.db) and prints them to the terminal.

Run:
    python export_qa.py              # prints to terminal
    python export_qa.py > qa_log.txt # saves to a file instead
"""

# ── IMPORTS ──────────────────────────────────────────────────────────────────

# 'sys' is a built-in Python module that gives us access to the Python
# interpreter itself. We only need one thing from it here: sys.exit(), which
# lets us stop the script early if there is nothing to export.
import sys

# These two functions come from our own observability.py file in this project.
#
#   init_db()   → creates the 'traces' table in obs_traces.db if it doesn't
#                 exist yet. Safe to call even when the table is already there —
#                 it just does nothing. We call it here so the script doesn't
#                 crash if someone runs it before ever asking a question.
#
#   get_traces() → reads rows from the traces table and returns them as a
#                  Python list of dicts. Each dict is one trace (one Q&A session).
from observability import init_db, get_traces


# ── SETUP ────────────────────────────────────────────────────────────────────

# Make sure the database file and table exist before we try to read from them.
init_db()

# Fetch every real trace from the database.
#
#   limit=10000  → return up to 10,000 rows. Our DB has ~50 rows right now,
#                  so this effectively means "give me everything".
#
#   real_only=True → skip rows where latency_ms < 1000. Those are rows written
#                    by the test suite (mock LLMs return in ~0.1ms). Real LLM
#                    calls always take at least 1 second, so this filter cleanly
#                    separates your actual queries from test noise.
#
# The result is a list of dicts, e.g.:
#   [
#     { "id": 267, "timestamp": "2026-05-14T14:28:41", "model": "qwen",
#       "query": "which asanas ...", "answer": "Based on ...",
#       "latency_ms": 202739.0, "top_score": 4.58, ... },
#     { ... },  ← next trace
#   ]
# Ordered newest first (highest id first).
traces = get_traces(limit=10000, real_only=True)


# ── EARLY EXIT IF NOTHING TO SHOW ────────────────────────────────────────────

# 'if not traces' is True when the list is empty (length 0).
# In that case we print a helpful message and exit with code 0.
# Exit code 0 means "finished successfully, just nothing to do".
# Exit code 1 (used for errors) would signal failure to any calling script.
if not traces:
    print("No real traces found.")
    sys.exit(0)


# ── HEADER ───────────────────────────────────────────────────────────────────

# len(traces) counts how many items are in the list.
# The \n at the end of the f-string adds a blank line after the header.
#
# f-strings (f"...") let you embed Python expressions directly inside curly
# braces {}. So f"Exporting {len(traces)} queries" becomes e.g.
# "Exporting 49 queries" at runtime.
print(f"Exporting {len(traces)} queries (newest first)\n")

# Print a visual divider line.
# "=" * 80 repeats the "=" character 80 times → a solid line across the terminal.
print("=" * 80)


# ── MAIN LOOP ────────────────────────────────────────────────────────────────

# Loop over every trace in the list. On each iteration, 't' is one dict —
# one complete row from the database.
for t in traces:

    # Print a one-line header for this trace.
    #
    # t['id']          → the auto-incremented row number from SQLite (e.g. 267)
    # t['timestamp']   → ISO date+time string, e.g. "2026-05-14T14:28:41"
    # t['model']       → which LLM answered: "nemotron", "gemma", or "qwen"
    # t['latency_ms']  → how long the full pipeline took in milliseconds
    #
    # :.0f is a format specifier meaning "format this float with 0 decimal places".
    # So 202739.123 becomes "202739". The 'f' stands for fixed-point (decimal) format.
    #
    # The leading \n adds a blank line before each trace so they don't run together.
    print(f"\n[{t['id']}] {t['timestamp']}  model:{t['model']}  latency:{t['latency_ms']:.0f}ms")

    # Print the user's question.
    # .strip() removes any leading or trailing whitespace (spaces, newlines, tabs)
    # that may have been stored in the database. Keeps the output tidy.
    print(f"\nQ: {t['query'].strip()}")

    # Print the LLM's answer. Same .strip() cleanup as above.
    print(f"\nA: {t['answer'].strip()}")

    # Print a lighter divider line between traces.
    # "-" * 80 is the same trick as "=" * 80 but uses dashes — visually lighter
    # than the "===" header so you can tell where one trace ends and the next begins.
    # The leading \n adds a blank line before the dashes.
    print("\n" + "-" * 80)
