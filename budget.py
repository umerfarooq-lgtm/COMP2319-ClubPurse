# budget.py -- Block 2: the token budget of ONE request.
# The key idea: tokens are RESERVED before a call is sent. A call that could push the request past the
# budget is never sent, so the budget is a hard ceiling, not something we notice afterwards.
import json

import config


def estimate_tokens(messages, tools=None, max_tokens=None) -> int:
    """Cautious upper estimate of one call: every character of the context / CHARS_PER_TOKEN, plus the
    largest reply the call may produce (max_tokens)."""
    chars = sum(len(str(m.get("content", ""))) + len(json.dumps(m.get("tool_calls", []))) for m in messages)
    if tools:
        chars += len(json.dumps(tools))
    return int(chars / config.CHARS_PER_TOKEN) + (max_tokens or config.MAX_TOKENS)


class Budget:
    def __init__(self, limit: int = None):
        self.limit = limit or config.TOKEN_BUDGET
        self.used_in = 0
        self.used_out = 0

    @property
    def used(self) -> int:
        return self.used_in + self.used_out

    @property
    def left(self) -> int:
        return self.limit - self.used

    def reserve(self, estimate: int) -> bool:
        """True if a call of this size still fits. Called BEFORE every model call."""
        return estimate <= self.left

    def charge(self, tokens_in: int, tokens_out: int = 0) -> None:
        """Called AFTER a call with the real counts Ollama reported."""
        self.used_in += tokens_in
        self.used_out += tokens_out
