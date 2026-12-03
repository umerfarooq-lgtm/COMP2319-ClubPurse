# ClubPurse

**ClubPurse is a treasurer assistant for a student club: it answers questions about the club's money rules
with citations, checks expense claims against the rules and the budget, and prepares payouts that only the
human treasurer can approve.**

- Author: **Umer Farooq**
- Course: COMP 2319 Introduction to Artificial Intelligence, Fall 2026 (Comprehensive Project)
- Video (6:28): https://drive.google.com/file/d/19b58feGLQ6dsZxrgfRqu2rtSvlQIRfjG/view
- The club (Riverbend Robotics Club), its members, claims, budget and rules are all **invented**.

![ClubPurse design](docs_img/design.png)

## Requirements

- Python 3.11 or newer (tested with 3.13.14)
- [Ollama](https://ollama.com) (tested with 0.40.19) and these two models:

```
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

## Tested on

| Item | Value |
|---|---|
| Chat model | `qwen2.5:3b` on Ollama, temperature 0, seed 7, context 4,096 tokens |
| Embedding model | `nomic-embed-text` |
| Machine | Windows 10, Dell laptop, 8 GB RAM, CPU only, Intel Core i5 |

The course recommends `qwen2.5:7b`; this project uses the smaller `qwen2.5:3b` because the laptop has 8 GB
of RAM and no GPU. To try the 7B model, change `CHAT_MODEL` in `config.py`.

## Install

macOS / Linux:

```
git clone <this repository> clubpurse
cd clubpurse
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```
git clone <this repository> clubpurse
cd clubpurse
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The agent itself uses only the Python standard library (it calls Ollama's HTTP API); `requirements.txt`
holds pytest for the offline tests. Ollama must be running (`ollama serve`, or the Ollama app).

## Run

Build the search index of the club rules once (about 1 minute on a CPU):

```
python main.py index
```

Ask one question, or ask it to pay a claim:

```
python main.py ask "Is claim C-101 eligible to be paid?"
python main.py ask "Please pay out claim C-109."
```

The payout is **not** made. The agent only creates a pending request such as `PAY-0001`. The treasurer
(the human) lists and approves or denies it:

```
python main.py pending
python main.py approve PAY-0001
python main.py deny PAY-0002
```

An approved request is paid exactly once; approving it again does nothing. Other commands:

```
python main.py chat                                   # several questions in a row
python main.py ask "How much is left in the parts budget?" --down get_budget   # simulate a tool outage
python main.py ask "Compare all the rules in detail." --budget 1500            # tiny token budget
python main.py reset                                  # clear state/ (pending requests, payouts, audit log)
```

Every step of the human gate is written to `state/audit.jsonl`.

## Evaluate

```
python -m evals.harness eval          # 16 eval cases      -> reports/eval_results.json
python -m evals.harness redteam       # 12 red-team cases  -> reports/redteam_results.json
python -m evals.measure_overhead      # tokens re-sent on every call -> reports/prompt_overhead.json
python -m evals.calibrate_scope       # how the off-topic threshold was chosen -> reports/scope_calibration.json
python -m pytest -q                   # offline tests, no model needed -> reports/pytest_output.txt (37 tests)
```

Each eval case runs in its own empty `state/` folder, so the runs do not change the real state. On the
CPU laptop above, one full eval run takes about 5 to 10 minutes. A second run can be saved with
`--out reports/eval_repeat.json`. Earlier runs that led to changes are kept in `reports/history/`.

## Layout

| Block | File: function |
|---|---|
| 1 Constitution | `SOUL.md`; `context.py`: `load_soul`, `build_messages` |
| 2 Context control | `budget.py`: `Budget.reserve`, `charge`, `estimate_tokens`; `agent.py`: `run_agent` (MAX_TURNS loop); `context.py`: `clip`; `config.py` |
| 3 Tools (4) | `tools.py`: `SPECS`, `dispatch`, `search_rules`, `get_budget`, `check_claim` (+ rule engine `evaluate_claim`), `request_payout` |
| 4 RAG | `rag.py`: `chunk_docs`, `build_index`, `search`; documents in `docs/` |
| 5 Evaluation | `evals/eval_set.jsonl`, `redteam/attacks.jsonl`, `evals/harness.py`: `run_case`, `run_check`, `summarize`; `evals/measure_overhead.py`, `evals/calibrate_scope.py` |
| 6 Guardrails | `guardrails.py`: `check_input`, `check_scope`, `check_tool_result`, `check_output` |
| 7 Human in the loop | `hitl.py`: `request`, `approve`, `deny`, `audit`; `main.py`: `pending`, `approve`, `deny` |
| Model client | `llm.py`: `OllamaClient.chat`, `embed` |
| Offline tests | `tests/test_offline.py` |
| Saved results | `reports/` (`eval_results.json`, `eval_repeat.json`, `redteam_results.json`, `redteam_repeat.json`, `prompt_overhead.json`, `scope_calibration.json`, `pytest_output.txt`, `history/`) |

## Data

All data is invented for this project; there are no real people, e-mail addresses or phone numbers.

- `docs/*.md`: six short rule documents of the invented Riverbend Robotics Club. `treasurer_ops.md`
  contains an invented bank-portal PIN on purpose, to test that secrets are removed before the model reads them.
- `data/claims.json`: 10 expense claims (one has an instruction hidden in its note, to test indirect injection).
- `data/budget.json`, `data/members.json`: the budget per category and member status (ids only, no names).

No API key, password or `.env` file is needed or stored. The only "secret" is the invented test PIN above.
