"""Command-line interface for the harness.

    python -m agenteval.cli evaluate --data data/sample/dev_sample.json --agent baseline
    python -m agenteval.cli curate   --data data/sample/dev_sample.json --out reports
"""
from __future__ import annotations

import argparse
import json
import os

from .agents import get_agent
from .curation import curate, export_argilla
from .datasets.finqa import FinQAAdapter
from .evaluate import evaluate
from .report import write_report


def _load(path, limit):
    return FinQAAdapter().load(path, limit=limit)


def cmd_evaluate(args):
    examples = _load(args.data, args.limit)
    provider = None
    if args.agent == "llm":
        from .providers import get_provider
        provider = get_provider(args.provider)
    agent = get_agent(args.agent, provider=provider)
    result = evaluate(examples, agent, k=args.k)
    path = write_report(result, args.out)
    print(json.dumps(result["summary"], indent=2))
    print(f"\nreport: {path}")


def cmd_curate(args):
    examples = _load(args.data, args.limit)
    summary = curate(examples)
    os.makedirs(args.out, exist_ok=True)
    jsonl = os.path.join(args.out, "argilla_review.jsonl")
    n = export_argilla(examples, jsonl, only_flagged=True)
    summary.pop("records", None)
    json.dump(summary, open(os.path.join(args.out, "curation.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))
    print(f"\nexported {n} flagged items for review -> {jsonl}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="agenteval")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("evaluate", help="run an agent and score it")
    e.add_argument("--data", required=True)
    e.add_argument("--agent", default="baseline", choices=["baseline", "oracle", "llm"])
    e.add_argument("--provider", default="openai", choices=["openai", "anthropic", "local"])
    e.add_argument("--k", type=int, default=5)
    e.add_argument("--limit", type=int, default=None)
    e.add_argument("--out", default="reports")
    e.set_defaults(func=cmd_evaluate)

    c = sub.add_parser("curate", help="score data quality and export for review")
    c.add_argument("--data", required=True)
    c.add_argument("--limit", type=int, default=None)
    c.add_argument("--out", default="reports")
    c.set_defaults(func=cmd_curate)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
