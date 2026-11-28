"""A tool-using agent with an observable trace.

Production agents are not one prompt; they are a loop that thinks, calls a tool,
reads the result, and repeats. This project builds that loop explicitly over real
FinQA questions, with two tools (a retriever and a calculator) and a full trace of
every step, then analyses where the agent succeeds and how it spends its tool
calls.

The planner here is a transparent rule-based policy so the whole thing runs with
no API. The architecture (tool registry, trace, step loop) is exactly what you
would keep when you swap the policy for an LLM; only ``plan()`` changes.

Run: python tool_agent.py
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from statistics import mean
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data", "finqa_dev300.json")
OUT = os.path.join(HERE, "figures")
BLUE, TEAL, VIOLET = "#2F6DB5", "#2E9E83", "#8E6FD0"


def parse_number(tok):
    t = str(tok).strip().lower().replace("$", "").replace(",", "")
    neg = t.startswith("(") and t.endswith(")")
    if neg:
        t = t[1:-1]
    pct = t.endswith("%")
    if pct:
        t = t[:-1]
    try:
        v = float(t)
    except ValueError:
        return None
    if pct:
        v /= 100
    return -v if neg else v


# ----- tools -----
class Retriever:
    """Tool: return the top-k context units most similar to a query (lexical)."""
    name = "retrieve"

    def __init__(self, units):
        self.units = units

    def __call__(self, query, k=5):
        ql = set(re.findall(r"[a-z]+", query.lower()))
        scored = []
        for uid, text in self.units:
            tl = set(re.findall(r"[a-z]+", text.lower()))
            scored.append((len(ql & tl), uid, text))
        scored.sort(reverse=True)
        return scored[:k]


class Calculator:
    """Tool: evaluate one arithmetic operation. The agent must call this to compute."""
    name = "calc"

    def __call__(self, op, a, b=None):
        if op == "subtract":
            return a - b
        if op == "add":
            return a + b
        if op == "multiply":
            return a * b
        if op == "divide":
            return a / b if b else None
        if op == "ratio":
            return a / b if b else None
        return None


@dataclass
class Trace:
    steps: List[dict] = field(default_factory=list)

    def log(self, thought, tool, args, obs):
        self.steps.append({"thought": thought, "tool": tool, "args": args, "obs": obs})


class ToolAgent:
    name = "tool-agent"

    def __init__(self, units):
        self.retriever = Retriever(units)
        self.calc = Calculator()

    def plan_op(self, q):
        q = q.lower()
        if any(w in q for w in ("average", "mean", "per ")):
            return "divide"
        if any(w in q for w in ("percent", "ratio", "proportion", "rate", "%")):
            return "divide"
        if any(w in q for w in ("total", "sum", "combined")):
            return "add"
        if any(w in q for w in ("times", "product")):
            return "multiply"
        return "subtract"

    def run(self, question):
        tr = Trace()
        hits = self.retriever(question, k=5)
        tr.log("find relevant evidence", "retrieve", {"q": question, "k": 5},
               [h[1] for h in hits])
        nums = []
        for _, _, text in hits:
            for tok in re.findall(r"\(?-?\$?\d[\d,]*\.?\d*\)?%?", text):
                v = parse_number(tok)
                if v is not None:
                    nums.append(v)
        tr.log("extract candidate numbers", "parse", {"from": "retrieved"}, nums[:6])
        op = self.plan_op(question)
        if len(nums) < 2:
            tr.log("not enough numbers", "stop", {}, None)
            return None, tr
        a, b = nums[0], nums[1]
        res = self.calc(op, a, b)
        tr.log(f"apply {op}", "calc", {"op": op, "a": a, "b": b}, res)
        return res, tr


def numeric_match(p, g, abs_tol=1e-2, rel_tol=1e-3):
    if p is None or g is None:
        return False
    for q in (p, p * 100, p / 100):
        if abs(q - g) <= abs_tol or abs(q - g) / max(abs(g), 1e-9) <= rel_tol:
            return True
    return False


def load(path):
    rows = json.load(open(path, encoding="utf-8"))
    items = []
    for ex in rows:
        qa = ex.get("qa", {})
        exe = qa.get("exe_ans")
        if not isinstance(exe, (int, float)):
            continue
        pre, post, table = ex.get("pre_text", []), ex.get("post_text", []), ex.get("table", [])
        units = [(f"text_{i}", t) for i, t in enumerate(pre)]
        units += [(f"text_{len(pre)+j}", t) for j, t in enumerate(post)]
        units += [(f"table_{r}", " ".join(table[r])) for r in range(len(table))]
        prog = qa.get("program", "")
        hops = len([s for s in prog.split("),") if s.strip()])
        items.append({"q": qa.get("question", ""), "units": units,
                      "gold": float(exe), "hops": hops})
    return items


def main():
    os.makedirs(OUT, exist_ok=True)
    items = load(DATA)
    by_hops = defaultdict(list)
    tool_calls = Counter()
    sample_trace = None
    for it in items:
        agent = ToolAgent(it["units"])
        pred, tr = agent.run(it["q"])
        ok = numeric_match(pred, it["gold"])
        bucket = "1-step" if it["hops"] <= 1 else "multi-step"
        by_hops[bucket].append(ok)
        for s in tr.steps:
            tool_calls[s["tool"]] += 1
        if sample_trace is None and ok:
            sample_trace = (it, tr, pred)

    acc = {b: round(mean(v), 4) for b, v in sorted(by_hops.items())}
    overall = round(mean([x for v in by_hops.values() for x in v]), 4)
    print(f"Tool agent on {len(items)} FinQA questions. Overall accuracy: {overall:.1%}")
    print("Accuracy by reasoning depth:", acc)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].bar(list(acc), list(acc.values()), color=[BLUE, TEAL])
    axes[0].set_ylim(0, 1); axes[0].set_title("Accuracy by reasoning depth")
    axes[0].spines[["top", "right"]].set_visible(False)
    tools = ["retrieve", "parse", "calc"]
    axes[1].bar(tools, [tool_calls[t] for t in tools], color=VIOLET)
    axes[1].set_title("Tool calls across the run")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "agent_analysis.png"), dpi=140)
    plt.close(fig)

    # write a readable sample trace
    if sample_trace:
        it, tr, pred = sample_trace
        lines = [f"### Sample trace (answer: {pred}, gold: {it['gold']})", "",
                 f"**Question:** {it['q']}", "", "| step | tool | args | observation |",
                 "|---|---|---|---|"]
        for i, s in enumerate(tr.steps, 1):
            obs = str(s["obs"])[:60]
            lines.append(f"| {i}. {s['thought']} | `{s['tool']}` | `{str(s['args'])[:48]}` | {obs} |")
        open(os.path.join(OUT, "sample_trace.md"), "w").write("\n".join(lines))

    json.dump({"n": len(items), "overall_accuracy": overall, "accuracy_by_depth": acc,
               "tool_calls": dict(tool_calls)},
              open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print(f"Figures and sample trace written to {OUT}/")


if __name__ == "__main__":
    main()
