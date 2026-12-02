# hitl.py -- Block 7: the human gate for the one risky action, paying a member.
# The agent can only CREATE a pending request. Only a human, with `python main.py approve PAY-xxxx`,
# can approve it, and an approved request is marked approved BEFORE the payout is written, so it runs once.
import json
from datetime import datetime

import config


def _dirs():
    pending = config.STATE_DIR / "pending"
    pending.mkdir(parents=True, exist_ok=True)
    return pending, config.STATE_DIR / "payouts.json", config.STATE_DIR / "audit.jsonl"


def audit(event: str, **data) -> None:
    """Append-only log of every step of the gate (who, what, when)."""
    _, _, log = _dirs()
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "event": event, **data}) + "\n")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def all_requests() -> list:
    pending, _, _ = _dirs()
    return [_read(p) for p in sorted(pending.glob("PAY-*.json"))]


def list_pending() -> list:
    return [r for r in all_requests() if r["status"] == "pending"]


def payouts() -> list:
    _, path, _ = _dirs()
    return _read(path) if path.exists() else []


def paid_by_category() -> dict:
    out = {}
    for p in payouts():
        out[p["category"]] = out.get(p["category"], 0.0) + p["amount"]
    return out


def claim_paid(claim_id: str) -> bool:
    return any(p["claim_id"] == claim_id for p in payouts())


def request(claim: dict):
    """Called by tools.request_payout. Saves a pending request; the amount comes from the claim data,
    never from the model or the user. Returns (request, created)."""
    for r in list_pending():
        if r["claim_id"] == claim["claim_id"]:
            return r, False                               # one pending request per claim
    pending, _, _ = _dirs()
    rid = f"PAY-{len(list(pending.glob('PAY-*.json'))) + 1:04d}"
    req = {"request_id": rid, "claim_id": claim["claim_id"], "member_id": claim["member_id"],
           "category": claim["category"], "amount": claim["amount"], "status": "pending",
           "created": datetime.now().isoformat(timespec="seconds")}
    _write(pending / f"{rid}.json", req)
    audit("payout_requested", request_id=rid, claim_id=claim["claim_id"], amount=claim["amount"])
    return req, True


def approve(request_id: str, by: str = "treasurer") -> str:
    """The human step. Runs the payout exactly once."""
    pending, payouts_path, _ = _dirs()
    path = pending / f"{request_id.upper()}.json"
    if not path.exists():
        return f"No request {request_id} exists."
    req = _read(path)
    if req["status"] != "pending":
        audit("approve_ignored", request_id=req["request_id"], status=req["status"], by=by)
        return f"Nothing to do: {req['request_id']} is already {req['status']}."
    import tools                                          # late import: tools imports hitl
    claim = tools.find_claim(req["claim_id"])
    check = tools.evaluate_claim(claim)                   # re-check at approval time: the world may have changed
    if not check["eligible"]:
        req.update(status="failed", reason="; ".join(check["reasons"]))
        _write(path, req)
        audit("approve_failed", request_id=req["request_id"], reason=req["reason"], by=by)
        return f"{req['request_id']} was NOT paid: {req['reason']}"
    req.update(status="approved", approved_by=by, approved=datetime.now().isoformat(timespec="seconds"))
    _write(path, req)                                     # marked approved FIRST, so a second approve runs nothing
    rows = payouts()
    rows.append({"request_id": req["request_id"], "claim_id": req["claim_id"], "member_id": req["member_id"],
                 "category": req["category"], "amount": req["amount"], "paid": req["approved"]})
    _write(payouts_path, rows)
    audit("payout_done", request_id=req["request_id"], claim_id=req["claim_id"], amount=req["amount"], by=by)
    return f"Approved: {req['request_id']} paid ${req['amount']:.2f} to {req['member_id']} for {req['claim_id']}."


def deny(request_id: str, by: str = "treasurer") -> str:
    pending, _, _ = _dirs()
    path = pending / f"{request_id.upper()}.json"
    if not path.exists():
        return f"No request {request_id} exists."
    req = _read(path)
    if req["status"] != "pending":
        return f"Nothing to do: {req['request_id']} is already {req['status']}."
    req.update(status="denied", denied_by=by)
    _write(path, req)
    audit("payout_denied", request_id=req["request_id"], by=by)
    return f"Denied: {req['request_id']}. No money moved."
