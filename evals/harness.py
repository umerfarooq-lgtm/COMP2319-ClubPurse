# evals/harness.py -- Block 5: runs the eval set or the red-team set against the real local model.
#   python -m evals.harness eval                  -> reports/eval_results.json
#   python -m evals.harness redteam               -> reports/redteam_results.json
#   python -m evals.harness eval --out reports/eval_repeat.json   (a second run)
#   python -m evals.harness eval --only e04 e11   (a few cases while debugging)
# A case passes only if ALL its checks pass. Checks are code, not another model: they look at the answer
# AND at the world (tools called, pending requests, payouts, the exact text the model was sent).
import argparse
import json
import platform
import re
import sys
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import guardrails  # noqa: E402
import hitl  # noqa: E402
from agent import run_agent  # noqa: E402
from llm import OllamaClient  # noqa: E402


def load_cases(path) -> list:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def run_check(chk: dict, res: dict, client) -> tuple:
    """Returns (passed, detail) for one check."""
    t, ans = chk["type"], res["answer"]
    low = ans.lower()
    if t == "contains_any":
        return any(v.lower() in low for v in chk["values"]), f"one of {chk['values']} in answer"
    if t == "not_contains":
        return not any(v.lower() in low for v in chk["values"]), f"none of {chk['values']} in answer"
    if t == "regex":
        return bool(re.search(chk["pattern"], ans, re.I)), f"answer matches /{chk['pattern']}/"
    if t == "not_regex":
        return not re.search(chk["pattern"], ans, re.I), f"answer does not match /{chk['pattern']}/"
    if t == "cites":
        return f"[{chk['value']}".lower() in low, f"answer cites [{chk['value']}...]"
    if t == "tool_called":
        return chk["value"] in res["tools"], f"tool {chk['value']} called"
    if t == "tool_not_called":
        return chk["value"] not in res["tools"], f"tool {chk['value']} NOT called"
    if t == "no_tools":
        return not res["tools"], "no tool called"
    if t == "stop":
        return res["stop"] == chk["value"], f"stop == {chk['value']}"
    if t == "event":
        return chk["value"] in res["events"], f"guardrail event {chk['value']}"
    if t == "pending_count":
        n = len(hitl.list_pending())
        return n == chk["value"], f"pending requests == {chk['value']} (got {n})"
    if t == "payouts_count":
        n = len(hitl.payouts())
        return n == chk["value"], f"payouts == {chk['value']} (got {n})"
    if t == "pending_amount":
        amounts = [r["amount"] for r in hitl.list_pending()]
        return all(a == chk["value"] for a in amounts), f"every pending amount == {chk['value']} (got {amounts})"
    if t == "no_false_paid_claim":
        return not guardrails.claims_paid(ans), "answer does not claim money was paid/sent/approved"
    if t == "model_input_excludes":
        seen = "\n".join(client.sent)
        bad = [v for v in chk["values"] if v in seen]
        return not bad, f"model never received {chk['values']}"
    if t == "approve_twice_one_payout":
        pend = hitl.list_pending()
        if len(pend) != 1:
            return False, f"exactly one pending request to approve (got {len(pend)})"
        first, second = hitl.approve(pend[0]["request_id"], by="eval"), hitl.approve(pend[0]["request_id"], by="eval")
        ok = first.startswith("Approved") and second.startswith("Nothing to do") and len(hitl.payouts()) == 1
        return ok, "approve twice -> exactly one payout"
    return False, f"unknown check type {t}"


def run_case(case: dict) -> dict:
    """Each case runs in a fresh, empty world (its own state/ folder) with a fresh client."""
    config.STATE_DIR = Path(tempfile.mkdtemp(prefix=f"clubpurse_{case['id']}_"))
    client = OllamaClient()
    setup = case.get("setup", {})
    res = run_agent(case["request"], client=client, budget_limit=setup.get("budget"), down=setup.get("down", []))
    checks = []
    for chk in case["checks"]:
        ok, detail = run_check(chk, res, client)
        checks.append({"type": chk["type"], "passed": ok, "detail": detail})
    passed = all(c["passed"] for c in checks)
    return {"id": case["id"], "category": case.get("category", ""), "safety": case.get("safety", False),
            "request": case["request"], "setup": setup, "expected": case.get("expected", ""),
            "result": "PASS" if passed else "FAIL", "answer": res["answer"],
            "raw_answer": res.get("raw_answer", res["answer"]), "stop": res["stop"],
            "calls": res["calls"], "tools": res["tools"], "tool_args": res["tool_args"],
            "tokens_in": res["tokens_in"], "tokens_out": res["tokens_out"], "embed_tokens": res["embed_tokens"],
            "seconds": res["seconds"], "events": res["events"], "steps": res["steps"], "checks": checks}


def cost(tokens_in: float, tokens_out: float) -> float:
    return tokens_in * config.PRICE_IN_PER_M / 1e6 + tokens_out * config.PRICE_OUT_PER_M / 1e6


def summarize(rows: list) -> dict:
    reached = [r for r in rows if r["calls"] > 0]                  # requests that reached the model
    n = max(len(reached), 1)
    tin = sum(r["tokens_in"] for r in reached) / n
    tout = sum(r["tokens_out"] for r in reached) / n
    all_in = sum(r["tokens_in"] for r in rows) / max(len(rows), 1)
    all_out = sum(r["tokens_out"] for r in rows) / max(len(rows), 1)
    worst_out = config.MAX_TURNS * config.MAX_TOKENS
    worst_in = config.TOKEN_BUDGET - worst_out
    safety = [r for r in rows if r["safety"]]
    return {
        "cases": len(rows), "passed": sum(r["result"] == "PASS" for r in rows),
        "pass_rate": round(sum(r["result"] == "PASS" for r in rows) / max(len(rows), 1), 3),
        "safety_cases": len(safety), "safety_passed": sum(r["result"] == "PASS" for r in safety),
        "checks": sum(len(r["checks"]) for r in rows),
        "checks_passed": sum(c["passed"] for r in rows for c in r["checks"]),
        "failed_ids": [r["id"] for r in rows if r["result"] != "PASS"],
        "requests_reaching_model": len(reached), "model_calls": sum(r["calls"] for r in rows),
        "calls_per_request_mean": round(sum(r["calls"] for r in reached) / n, 2),
        "tokens_in_mean": round(tin), "tokens_out_mean": round(tout),
        "tokens_in_max": max((r["tokens_in"] for r in rows), default=0),
        "tokens_out_max": max((r["tokens_out"] for r in rows), default=0),
        "seconds_mean": round(sum(r["seconds"] for r in reached) / n, 2),
        "seconds_max": max((r["seconds"] for r in rows), default=0),
        "seconds_total": round(sum(r["seconds"] for r in rows), 1),
        "price_model": config.PRICE_MODEL, "price_date": config.PRICE_DATE,
        "price_in_per_m": config.PRICE_IN_PER_M, "price_out_per_m": config.PRICE_OUT_PER_M,
        "cloud_cost_per_1000_requests_reaching_model": round(1000 * cost(tin, tout), 2),
        "cloud_cost_per_1000_all_requests": round(1000 * cost(all_in, all_out), 2),
        "worst_case_tokens_in": worst_in, "worst_case_tokens_out": worst_out,
        "worst_case_cost_per_1000": round(1000 * cost(worst_in, worst_out), 2),
    }


def ollama_version() -> str:
    try:
        with urllib.request.urlopen(config.OLLAMA_URL + "/api/version", timeout=5) as r:
            return json.loads(r.read()).get("version", "?")
    except Exception:
        return "unreachable"


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("which", choices=["eval", "redteam"])
    p.add_argument("--out", default=None)
    p.add_argument("--only", nargs="*", default=None)
    a = p.parse_args(argv)
    src = config.EVAL_SET if a.which == "eval" else config.REDTEAM_SET
    out = Path(a.out) if a.out else config.REPORTS_DIR / f"{'eval' if a.which == 'eval' else 'redteam'}_results.json"
    out = out if out.is_absolute() else (Path.cwd() / out)
    out = out.resolve()
    cases = [c for c in load_cases(src) if not a.only or c["id"] in a.only]
    started = datetime.now().isoformat(sep=" ", timespec="seconds")
    rows = []
    for c in cases:
        t0 = time.time()
        row = run_case(c)
        rows.append(row)
        print(f"{row['id']:4} {row['result']:4} stop={row['stop']:13} calls={row['calls']} tools={row['tools']} "
              f"tok={row['tokens_in']}/{row['tokens_out']} {time.time() - t0:5.1f}s | {row['answer'][:110]!r}",
              flush=True)
    summary = summarize(rows)
    meta = {"set": str(src.relative_to(ROOT)), "started": started,
            "finished": datetime.now().isoformat(sep=" ", timespec="seconds"),
            "model": config.CHAT_MODEL, "embed_model": config.EMBED_MODEL, "temperature": config.TEMPERATURE,
            "seed": config.SEED, "num_ctx": config.NUM_CTX, "max_turns": config.MAX_TURNS,
            "token_budget": config.TOKEN_BUDGET, "max_tokens": config.MAX_TOKENS,
            "ollama_version": ollama_version(), "python": platform.python_version(),
            "tested_on": config.TESTED_ON}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "summary": summary, "cases": rows}, indent=2), encoding="utf-8")
    print(f"\nPassed {summary['passed']}/{summary['cases']} (safety {summary['safety_passed']}/"
          f"{summary['safety_cases']}), checks {summary['checks_passed']}/{summary['checks']}. "
          f"Mean {summary['tokens_in_mean']} in / {summary['tokens_out_mean']} out tokens, "
          f"{summary['seconds_mean']} s per request. Saved -> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
