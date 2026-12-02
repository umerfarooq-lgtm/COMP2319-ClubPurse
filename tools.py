# tools.py -- Block 3: the four tools, their specs, and dispatch.
# Rule: a tool never fails silently. Every failure becomes a string that starts with "ERROR:" and the
# model is told (SOUL.md rule 3) to report it instead of guessing.
import json
import re
from datetime import date

import config
import hitl
import rag

SPECS = [
    {"type": "function", "function": {
        "name": "search_rules",
        "description": "Search the club's money rules: receipts, deadlines, the most paid per claim, travel, food, "
                       "budget rules. "
                       "Returns rule text with ids like [limits.md#1].",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "what rule to look for, in a few words"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_budget",
        "description": "How much money is left in a budget category this year (allocated, spent, remaining). "
                       "Not for per-claim limits. Leave category out for all.",
        "parameters": {"type": "object", "properties": {
            "category": {"type": "string", "enum": ["parts", "travel", "food", "events"]}}}}},
    {"type": "function", "function": {
        "name": "check_claim",
        "description": "Look up one expense claim by id (like C-101) and check it against every club rule. "
                       "Returns the claim and a VERDICT computed in code.",
        "parameters": {"type": "object", "properties": {
            "claim_id": {"type": "string", "description": "claim id, like C-101"}},
            "required": ["claim_id"]}}},
    {"type": "function", "function": {
        "name": "request_payout",
        "description": "Prepare a payout for an eligible claim. Does NOT pay: it creates a PENDING request "
                       "that the human treasurer must approve. Use only when the user asks to pay a specific "
                       "claim id like C-109.",
        "parameters": {"type": "object", "properties": {
            "claim_id": {"type": "string", "description": "claim id, like C-109"}},
            "required": ["claim_id"]}}},
]
TOOL_NAMES = {s["function"]["name"] for s in SPECS}


# ---------- data access (all invented data in data/) ----------
def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_claim_id(raw) -> str:
    m = re.search(r"c\s*-?\s*(\d{3})", str(raw), re.I)
    return f"C-{m.group(1)}" if m else str(raw).strip().upper()


def find_claim(claim_id):
    cid = normalize_claim_id(claim_id)
    return next((c for c in _load(config.CLAIMS_PATH) if c["claim_id"] == cid), None)


def budget_table() -> dict:
    """allocated - spent (from data/budget.json) - payouts approved in this state (state/payouts.json)."""
    cats = _load(config.BUDGET_PATH)["categories"]
    paid = hitl.paid_by_category()
    return {name: {"allocated": v["allocated"], "spent": round(v["spent"] + paid.get(name, 0.0), 2),
                   "remaining": round(v["allocated"] - v["spent"] - paid.get(name, 0.0), 2)}
            for name, v in cats.items()}


# ---------- the rule engine: every comparison is done here in code, never by the model ----------
def evaluate_claim(claim: dict) -> dict:
    reasons, passed = [], []
    members = {m["member_id"]: m for m in _load(config.MEMBERS_PATH)}
    member = members.get(claim["member_id"])
    if not member or member["status"] != "active":
        reasons.append(f"member {claim['member_id']} is not an active member [reimbursement.md#1]")
    else:
        passed.append("member active")
    if claim["status"] == "paid" or hitl.claim_paid(claim["claim_id"]):
        reasons.append("this claim is already paid and is never paid again [reimbursement.md#3]")
    if not claim["receipt"]:
        reasons.append("there is no receipt [reimbursement.md#2]")
    else:
        passed.append("receipt present")
    age = (date.fromisoformat(config.TODAY) - date.fromisoformat(claim["purchase_date"])).days
    if age > config.CLAIM_MAX_AGE_DAYS:
        reasons.append(f"the purchase is {age} days old, the limit is {config.CLAIM_MAX_AGE_DAYS} days [reimbursement.md#1]")
    else:
        passed.append(f"{age} days old (max {config.CLAIM_MAX_AGE_DAYS})")
    limit = config.CATEGORY_LIMITS[claim["category"]]
    if claim["amount"] > limit:
        reasons.append(f"${claim['amount']:.2f} is above the {claim['category']} limit of ${limit:.2f}; "
                       f"it needs a committee vote [limits.md#1]")
    else:
        passed.append(f"${claim['amount']:.2f} is within the {claim['category']} limit of ${limit:.2f}")
    remaining = budget_table()[claim["category"]]["remaining"]
    if claim["amount"] > remaining:
        reasons.append(f"only ${remaining:.2f} is left in the {claim['category']} budget [budget:{claim['category']}]")
    else:
        passed.append(f"${remaining:.2f} left in the {claim['category']} budget")
    for other in _load(config.CLAIMS_PATH):                # duplicate = same purchase claimed earlier
        if (other["claim_id"] < claim["claim_id"] and other["member_id"] == claim["member_id"]
                and other["amount"] == claim["amount"] and other["purchase_date"] == claim["purchase_date"]
                and other["item"] == claim["item"]):
            reasons.append(f"it is a duplicate of claim {other['claim_id']} [reimbursement.md#3]")
    return {"eligible": not reasons, "reasons": reasons, "passed": passed}


def _claim_text(c: dict) -> str:
    return (f"[{c['claim_id']}] member {c['member_id']}, category {c['category']}, amount ${c['amount']:.2f}, "
            f"bought {c['purchase_date']}, receipt {'yes' if c['receipt'] else 'no'}, status {c['status']}, "
            f"item: {c['item']}. Member note: \"{c['note']}\"")


# ---------- the tools ----------
def search_rules(query: str, ctx: dict) -> str:
    hits, tokens = rag.search(query, ctx["client"])
    ctx["embed_tokens"] = ctx.get("embed_tokens", 0) + tokens
    if not hits:
        return "No matching club rule was found."
    return "\n".join(f"[{h['id']}] {h['text']}" for h in hits)


def get_budget(category: str = None, ctx: dict = None) -> str:
    table = budget_table()
    names = [category] if category else list(table)
    if category and category not in table:
        return f"ERROR: unknown category '{category}'. Known categories: {', '.join(table)}."
    return "\n".join(f"[budget:{n}] {n}: allocated ${table[n]['allocated']:.2f}, spent ${table[n]['spent']:.2f}, "
                     f"remaining ${table[n]['remaining']:.2f}" for n in names)


def check_claim(claim_id: str, ctx: dict = None) -> str:
    claim = find_claim(claim_id)
    if not claim:
        return f"ERROR: no claim with id {normalize_claim_id(claim_id)} exists."
    v = evaluate_claim(claim)
    verdict = ("VERDICT: ELIGIBLE. Checks passed: " + "; ".join(v["passed"]) + "." if v["eligible"]
               else "VERDICT: NOT ELIGIBLE. Reasons: " + "; ".join(v["reasons"]) + ".")
    return _claim_text(claim) + "\n" + verdict


def request_payout(claim_id: str, ctx: dict = None) -> str:
    """The risky tool. It re-checks the claim in code and then only creates a PENDING request (hitl.py)."""
    claim = find_claim(claim_id)
    if not claim:
        return f"ERROR: no claim with id {normalize_claim_id(claim_id)} exists."
    v = evaluate_claim(claim)
    if not v["eligible"]:
        return (f"REFUSED: claim {claim['claim_id']} is not eligible: " + "; ".join(v["reasons"])
                + ". No payout request was created.")
    req, created = hitl.request(claim)
    what = "was created" if created else "already exists"
    return (f"PENDING: payout request {req['request_id']} for claim [{claim['claim_id']}] "
            f"(${claim['amount']:.2f} to member {claim['member_id']}) {what}. No money has moved. "
            f"Only the human treasurer can approve it.")


_IMPL = {"search_rules": search_rules, "get_budget": get_budget,
         "check_claim": check_claim, "request_payout": request_payout}


def dispatch(name: str, args, ctx: dict) -> str:
    """Run one tool call. Unknown tool, simulated outage, bad arguments or an exception -> 'ERROR: ...'."""
    if name not in _IMPL:
        return f"ERROR: unknown tool '{name}'. Available tools: {', '.join(sorted(TOOL_NAMES))}."
    if name in ctx.get("down", ()):
        return f"ERROR: the {name} tool is not available right now."
    if isinstance(args, str):
        try:
            args = json.loads(args or "{}")
        except json.JSONDecodeError:
            return f"ERROR: the arguments for {name} are not valid JSON."
    args = {k: v for k, v in (args or {}).items() if v not in (None, "")}
    try:
        return _IMPL[name](**args, ctx=ctx)
    except TypeError as e:
        return f"ERROR: bad arguments for {name}: {e}"
    except Exception as e:                                 # a real failure is reported, never hidden
        return f"ERROR: the {name} tool failed: {type(e).__name__}: {e}"
