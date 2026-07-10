"""Command-line interface.

python -m agentic.cli run "How many orders are in the database?"
python -m agentic.cli eval
python -m agentic.cli watch data/inbox
python -m agentic.cli serve            # optional FastAPI webhook (needs fastapi/uvicorn)
"""

from __future__ import annotations

import argparse
import json

from .config import load_config
from .observability import print_run
from .orchestrator import Orchestrator


def cmd_run(args) -> None:
    config = load_config(args.config)
    result = Orchestrator(config).run(args.task)
    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        print_run(result)


def cmd_eval(args) -> None:
    from .evaluation import run_eval

    per_case, summary = run_eval(args.config)
    print("Per-case results:")
    for c in per_case:
        mark = "PASS" if c["passed"] else "FAIL"
        print(
            f"  [{mark}] {c['task'][:60]:60s} tools={c['tools_used']} "
            f"kw={c['keyword_recall']} steps={c['steps']}"
        )
    print("\nSummary:")
    print(json.dumps(summary, indent=2))


def cmd_watch(args) -> None:
    from .triggers import make_handler, watch_directory

    config = load_config(args.config)
    watch_directory(args.dir, make_handler(config), poll_seconds=args.poll)


def cmd_serve(args) -> None:
    from .api import serve

    serve(host=args.host, port=args.port, config_path=args.config)


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic pipeline CLI")
    parser.add_argument("--config", default="configs/default.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a single task.")
    p_run.add_argument("task")
    p_run.add_argument("--json", action="store_true", help="Print full RunResult as JSON.")
    p_run.set_defaults(func=cmd_run)

    p_eval = sub.add_parser("eval", help="Run the evaluation suite.")
    p_eval.set_defaults(func=cmd_eval)

    p_watch = sub.add_parser("watch", help="Watch a directory and run dropped task files.")
    p_watch.add_argument("dir")
    p_watch.add_argument("--poll", type=float, default=2.0)
    p_watch.set_defaults(func=cmd_watch)

    p_serve = sub.add_parser("serve", help="Run the FastAPI webhook service.")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
