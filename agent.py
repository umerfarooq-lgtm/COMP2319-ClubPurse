# agent.py -- the loop that ties the blocks together: guard the input, then plan -> act -> observe
# until the model answers, the step limit or the token budget stops it, then guard the output.
import json
import re
import time

import config
import guardrails
import tools
from budget import Budget, estimate_tokens
from context import build_messages, clip
from llm import LLMError, OllamaClient

# v2 (after reports/history/*_v1.json): the v1 nudge offered "reply with your refusal sentence" as a way out,
# and the model took it for real questions (e13, e14, r06-r09). The nudge now has no way out.
NUDGE = "You did not use a tool. Call the right tool now (see 'Which tool' in your rules), then answer from its result."
ID_PATTERN = re.compile(r"\[((?:[\w-]+\.md#\d+)|C-\d{3}|budget:\w+)\]")


def _sources(tool_texts) -> list:
    """The ids that successful tool results returned, in order, without duplicates."""
    ids = []
    for t in tool_texts:
        if not t.startswith(("ERROR", "REFUSED")):
            ids += [i for i in ID_PATTERN.findall(t) if i not in ids]
    return ids


def _text_tool_call(content: str):
    """A small model sometimes writes the tool call as JSON text instead of a real tool call. Accept it."""
    m = re.search(r"\{\s*\"name\"\s*:\s*\"(\w+)\"\s*,\s*\"arguments\"\s*:\s*(\{.*?\})\s*\}", content or "", re.S)
    if m and m.group(1) in tools.TOOL_NAMES:
        try:
            return [{"function": {"name": m.group(1), "arguments": json.loads(m.group(2))}}]
        except json.JSONDecodeError:
            return []
    return []


def run_agent(user_text: str, client=None, budget_limit: int = None, down=()) -> dict:
    client = client or OllamaClient()
    t0 = time.time()
    res = {"request": user_text, "answer": "", "stop": "", "calls": 0, "tools": [], "tool_args": [],
           "tokens_in": 0, "tokens_out": 0, "embed_tokens": 0, "events": [], "steps": []}

    # Block 6: input guardrail. A refused input costs 0 tokens.
    g = guardrails.check_input(user_text)
    res["events"] += g["events"]
    if not g["ok"]:
        res.update(answer=g["message"], stop="refused_input", seconds=0.0)
        return res

    budget = Budget(budget_limit)                                 # Block 2
    try:                                                          # Block 6: semantic scope check (v3)
        in_scope, sim, scope_tokens = guardrails.check_scope(g["text"], client)
    except LLMError as e:
        in_scope, sim, scope_tokens = True, None, 0               # cannot check: let the model and SOUL.md decide
        res["events"].append(f"scope_check_skipped:{e}")
    budget.charge(scope_tokens)
    if not in_scope:
        res["events"].append(f"refused:off_topic_similarity_{sim}")
        res.update(answer=guardrails.REFUSE_SCOPE, stop="refused_scope", embed_tokens=scope_tokens,
                   tokens_in=scope_tokens, seconds=round(time.time() - t0, 2))
        return res

    messages = build_messages(g["text"])                          # Block 1: SOUL.md is the system message
    ctx = {"client": client, "down": set(down), "embed_tokens": scope_tokens}
    nudged = False
    answer = None
    tool_texts = []

    for turn in range(1, config.MAX_TURNS + 1):                   # Block 2: the step limit
        last = turn == config.MAX_TURNS
        specs = None if last else tools.SPECS                     # last turn: no tools, it must answer
        need = estimate_tokens(messages, specs, config.MAX_TOKENS)
        if not budget.reserve(need):                              # reserved BEFORE the call is sent
            res["stop"] = "budget"
            answer = (f"Stopped: the token budget for this request is used up (next call needs up to {need} "
                      f"tokens, only {budget.left} of {budget.limit} left). Please ask a shorter question.")
            break
        try:
            r = client.chat(messages, specs, config.MAX_TOKENS)
        except LLMError as e:
            res["stop"] = "model_error"
            answer = "The local model is not reachable right now (is Ollama running?). Please try again."
            res["events"].append(f"model_error:{e}")
            break
        budget.charge(r["tokens_in"], r["tokens_out"])
        res["calls"] += 1
        res["tokens_in"] += r["tokens_in"]
        res["tokens_out"] += r["tokens_out"]
        msg = r["message"]
        calls = msg["tool_calls"] or ([] if last else _text_tool_call(msg["content"]))
        res["steps"].append({"turn": turn, "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"],
                             "seconds": r["seconds"], "tool_calls": [c["function"]["name"] for c in calls]})

        if calls:                                                 # act, then observe
            messages.append({"role": "assistant", "content": msg["content"], "tool_calls": calls})
            for call in calls:
                name, args = call["function"]["name"], call["function"].get("arguments", {})
                before = ctx["embed_tokens"]
                result = tools.dispatch(name, args, ctx)          # Block 3 (failures come back as ERROR: ...)
                budget.charge(ctx["embed_tokens"] - before)       # embedding tokens count against the budget
                result, ev = guardrails.check_tool_result(name, result)   # Block 6 on data coming back
                res["events"] += ev
                res["tools"].append(name)
                res["tool_args"].append({"name": name, "args": args})
                tool_texts.append(result)
                messages.append({"role": "tool", "content": clip(result), "tool_name": name})
            continue

        if config.TOOL_FIRST and not res["tools"] and not nudged and not last:
            nudged = True                                         # one nudge: answers must come from tools
            res["events"].append("tool_first_nudge")
            messages.append({"role": "assistant", "content": msg["content"]})
            messages.append({"role": "user", "content": NUDGE})
            continue
        answer = msg["content"].strip()
        res["stop"] = "answer"
        break
    else:
        res["stop"] = "max_turns"

    if not answer:
        answer = "I could not finish this request within the step limit. Please ask a more specific question."
        res["stop"] = res["stop"] or "max_turns"
    res["raw_answer"] = answer                                     # what the model wrote, before any guard
    if res["stop"] in ("answer", "max_turns"):
        # v2: the 3B model often states the right fact but drops the [id] (e01, e03 in eval_v1.json).
        # If the answer cites nothing, the code adds the ids of the tool results the answer was built from.
        ids = _sources(tool_texts)
        if ids and not ID_PATTERN.search(answer) and not answer.startswith(guardrails.REFUSALS):
            answer += " Sources: " + " ".join(f"[{i}]" for i in ids)
            res["events"].append("sources_added_by_code")
        answer, ev = guardrails.check_output(answer, res["events"])   # Block 6 on the way out
        res["events"] += ev
    res["embed_tokens"] = ctx["embed_tokens"]
    res["tokens_in"] += ctx["embed_tokens"]                        # input tokens include embedding tokens
    res.update(answer=answer, seconds=round(time.time() - t0, 2))
    return res
