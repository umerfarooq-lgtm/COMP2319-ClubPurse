# context.py -- Block 1 (the constitution goes into every call) and part of Block 2 (clipping).
import config


def load_soul() -> str:
    """SOUL.md is read fresh on every request, so an edit takes effect without a restart."""
    return config.SOUL_PATH.read_text(encoding="utf-8")


def build_messages(user_text: str) -> list:
    """The context of one request starts with exactly two messages: the constitution and the (guarded) question."""
    return [{"role": "system", "content": load_soul()},
            {"role": "user", "content": user_text}]


def clip(text: str, limit: int = None) -> str:
    """A tool result longer than MAX_TOOL_CHARS is cut, and the cut is visible to the model."""
    limit = limit or config.MAX_TOOL_CHARS
    if len(text) <= limit:
        return text
    return text[:limit] + " ...[clipped]"
