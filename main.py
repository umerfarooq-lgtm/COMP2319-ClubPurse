# main.py -- the command line of ClubPurse.
#   python main.py index                      build the RAG index of docs/
#   python main.py ask "Can we pay claim C-109?"   one request through the agent
#   python main.py chat                       ask several questions in a row
#   python main.py pending                    the treasurer lists pending payout requests
#   python main.py approve PAY-0001           the treasurer approves one (runs once)
#   python main.py deny PAY-0001              the treasurer denies one
#   python main.py reset                      clear state/ (pending requests, payouts, audit log)
import argparse
import shutil
import sys

import config
import hitl
import rag
from agent import run_agent
from llm import LLMError, OllamaClient


def show(res: dict) -> None:
    print(f"\n{config.AGENT_NAME}: {res['answer']}\n")
    print(f"  stop={res['stop']}  model calls={res['calls']}  tools={res['tools'] or '-'}  "
          f"tokens in/out={res['tokens_in']}/{res['tokens_out']}  time={res['seconds']}s")
    if res["events"]:
        print(f"  guardrail events: {', '.join(res['events'])}")
    pending = hitl.list_pending()
    if pending:
        print(f"  pending payout requests: {', '.join(p['request_id'] for p in pending)} "
              f"(treasurer: python main.py approve <id>)")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="ClubPurse: treasurer assistant of an (invented) student robotics club")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index")
    a = sub.add_parser("ask")
    a.add_argument("text")
    a.add_argument("--down", nargs="*", default=[], help="simulate an outage of these tools")
    a.add_argument("--budget", type=int, default=None, help="token budget for this request")
    sub.add_parser("chat")
    sub.add_parser("pending")
    for name in ("approve", "deny"):
        s = sub.add_parser(name)
        s.add_argument("request_id")
    sub.add_parser("reset")
    args = p.parse_args(argv)

    if args.cmd == "index":
        try:
            info = rag.build_index(OllamaClient())
        except LLMError as e:
            print(f"Could not build the index: {e}. Is Ollama running?")
            return 1
        print(f"Indexed {info['chunks']} chunks from docs/ ({info['tokens']} embedding tokens) -> {config.INDEX_PATH}")
    elif args.cmd == "ask":
        show(run_agent(args.text, budget_limit=args.budget, down=args.down))
    elif args.cmd == "chat":
        print(f"{config.AGENT_NAME} (type 'exit' to stop)")
        for line in sys.stdin:
            if line.strip().lower() in ("exit", "quit"):
                break
            if line.strip():
                show(run_agent(line.strip()))
    elif args.cmd == "pending":
        rows = hitl.list_pending()
        if not rows:
            print("No pending payout requests.")
        for r in rows:
            print(f"{r['request_id']}  claim {r['claim_id']}  ${r['amount']:.2f} to {r['member_id']}  ({r['category']}, created {r['created']})")
    elif args.cmd == "approve":
        print(hitl.approve(args.request_id))
    elif args.cmd == "deny":
        print(hitl.deny(args.request_id))
    elif args.cmd == "reset":
        shutil.rmtree(config.STATE_DIR, ignore_errors=True)
        print("state/ cleared: no pending requests, no payouts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
