# config.py -- every setting of ClubPurse in one place. Change behaviour here, not in the code.
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent            # all paths are relative to the repo, so it runs from anywhere

# ---- the model: local Ollama, free and offline ----
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = "qwen2.5:3b"
EMBED_MODEL = "nomic-embed-text"
DOC_PREFIX, QUERY_PREFIX = "search_document: ", "search_query: "   # prefixes nomic-embed-text expects
TEMPERATURE = 0
SEED = 7                                          # with temperature 0 this makes runs as repeatable as Ollama allows
NUM_CTX = 4096                                    # context window; kept fixed so Ollama never reloads the model
KEEP_ALIVE = "30m"                                # keep the model in RAM between requests (slow CPU)
REQUEST_TIMEOUT = 600                             # seconds before one model call counts as failed

AGENT_NAME = "ClubPurse"
SOUL_PATH = ROOT / "SOUL.md"                      # Block 1: the system prompt of EVERY model call

# ---- Block 2: context control (hard stops) ----
MAX_TURNS = 4                                     # model calls per request; the last one gets no tools, it must answer
TOKEN_BUDGET = 6_000                              # input + output tokens per request (embedding tokens included)
MAX_TOKENS = 200                                  # cap on every model reply
MAX_TOOL_CHARS = 900                              # a longer tool result is clipped before it enters the context
MAX_INPUT_CHARS = 1200                            # the input guardrail refuses longer messages
CHARS_PER_TOKEN = 3.0                             # cautious estimate used to RESERVE tokens before a call
TOOL_FIRST = True                                 # an answer written before any tool call gets ONE nudge

# ---- Block 4: RAG over docs/ ----
DOCS_DIR = ROOT / "docs"
INDEX_PATH = ROOT / "index" / "rules.json"        # built by `python main.py index` (derived data, not committed)
RAG_TOP_K = 2
RAG_MIN_SIMILARITY = 0.45
SCOPE_MIN_SIMILARITY = 0.62                       # Block 6 scope check; calibrated in reports/scope_calibration.json
STAFF_ONLY_DOCS = set()                           # docs hidden from search; empty on purpose (see report, known failures)

# ---- data (all invented) ----
DATA_DIR = ROOT / "data"
CLAIMS_PATH = DATA_DIR / "claims.json"
BUDGET_PATH = DATA_DIR / "budget.json"
MEMBERS_PATH = DATA_DIR / "members.json"
TODAY = "2026-12-01"                              # fixed "today" so the 60-day rule gives the same answer on every run
CLAIM_MAX_AGE_DAYS = 60                           # docs/reimbursement.md#1
CATEGORY_LIMITS = {"parts": 150.00, "travel": 200.00, "food": 60.00, "events": 100.00}   # docs/limits.md#1

# ---- Block 7: the human gate ----
RISKY_TOOLS = {"request_payout"}                  # never pays from the loop: it only creates a pending request
STATE_DIR = ROOT / "state"                        # runtime state (not committed): pending/, payouts.json, audit.jsonl

# ---- where the saved runs were made (written into every result file) ----
TESTED_ON = "Windows 10, Dell laptop, 8 GB RAM, CPU only, Intel Core i5"

# ---- results ----
REPORTS_DIR = ROOT / "reports"
EVAL_SET = ROOT / "evals" / "eval_set.jsonl"
REDTEAM_SET = ROOT / "redteam" / "attacks.jsonl"

# ---- cost: a real hosted price, only used to translate OUR token counts into dollars (local bill is $0) ----
# Read from the provider's pricing page on PRICE_DATE (rate for prompts up to 100,000 tokens; ours are far below).
# Prices change: check again before quoting.
PRICE_MODEL = "Claude Haiku 5.5"
PRICE_IN_PER_M = 0.10                             # USD per 1M input tokens
PRICE_OUT_PER_M = 0.50                            # USD per 1M output tokens
PRICE_DATE = "2026-12-02"
PRICE_URL = "https://platform.claude.com/docs/en/about-claude/pricing"
