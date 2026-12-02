# evals/measure_overhead.py -- how many tokens are re-sent on EVERY model call (SOUL.md + tool specs).
# Used for the "one saving" idea in the cost report.   python -m evals.measure_overhead
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import tools  # noqa: E402
from context import load_soul  # noqa: E402
from llm import OllamaClient  # noqa: E402


def prompt_tokens(client, system, with_tools) -> int:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": "hi"}]
    return client.chat(msgs, tools.SPECS if with_tools else None, max_tokens=1)["tokens_in"]


def main() -> int:
    c = OllamaClient()
    base = prompt_tokens(c, "", False)                        # chat template + "hi"
    soul = prompt_tokens(c, load_soul(), False) - base
    specs = prompt_tokens(c, load_soul(), True) - base - soul
    out = {"soul_md_tokens": soul, "tool_specs_tokens": specs, "fixed_overhead_per_call": soul + specs,
           "template_and_hi_tokens": base, "model": config.CHAT_MODEL,
           "how": "prompt_eval_count of three calls: empty system, SOUL.md only, SOUL.md + tool specs"}
    path = config.REPORTS_DIR / "prompt_overhead.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
