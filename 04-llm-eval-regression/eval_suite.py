"""LLM Evaluation and Regression Suite.

Shipping model and prompt changes without an eval is how agents silently regress.
This project is a small evaluation framework that runs several "systems under
test" over the same benchmark, scores them, breaks the scores down by question
type, and runs a regression gate: it fails a candidate if it drops on any
category versus a baseline by more than a threshold. That gate is what you put in
CI so a change that helps overall but breaks one slice cannot ship.

To make the framework's behaviour visible with honest, separable numbers, the
systems here are controlled reference solvers built on FinQA's gold reasoning
programs:
  - ``full_solver``     executes the gold program  (strong system, high accuracy)
  - ``no_table_ops``    same, but cannot do table aggregations (a capability gap)
  - ``broken_subtract`` full_solver with subtraction deliberately broken
                        (simulates a prompt/model change that regressed one slice)

A real LLM-backed system registers exactly the same way (a callable item -> number);
only the solver changes, not the framework.

Run: python eval_suite.py
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data", "finqa_dev300.json")
OUT = os.path.join(HERE, "figures")

CONSTS = {f"const_{i}": float(i) for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 100, 1000)}
CONSTS["const_m1"] = -1.0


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


def _resolve(a, res):
    if a.startswith("#"):
        i = int(a[1:])
        return res[i] if 0 <= i < len(res) else None
    if a in CONSTS:
        return CONSTS[a]
    return parse_number(a)


def execute(program, table, skip_table_ops=False, break_subtract=False):
    """Minimal executor over FinQA programs; variants model capability changes."""
    if not program:
        return None
    res = []
    for m in re.finditer(r"([a-z_]+)\(([^()]*)\)", program):
        op, args = m.group(1), [x.strip() for x in m.group(2).split(",") if x.strip()]
        try:
            if op in ("add", "subtract", "multiply", "divide", "greater"):
                a, b = _resolve(args[0], res), _resolve(args[1], res)
                if a is None or b is None:
                    return None
                if op == "subtract":
                    r = (a + b) if break_subtract else (a - b)   # deliberate bug
                elif op == "add":
                    r = a + b
                elif op == "multiply":
                    r = a * b
                elif op == "divide":
                    r = a / b if b else None
                else:
                    r = 1.0 if a > b else 0.0
            elif op.startswith("table_"):
                if skip_table_ops:
                    return None                                   # capability gap
                vals = [parse_number(c) for row in table[1:] for c in row[1:]]
                vals = [v for v in vals if v is not None]
                if not vals:
                    return None
                r = {"table_sum": sum(vals), "table_average": sum(vals) / len(vals),
                     "table_max": max(vals), "table_min": min(vals)}.get(op)
            else:
                return None
            if r is None:
                return None
            res.append(r)
        except (IndexError, ZeroDivisionError, ValueError, TypeError):
            return None
    return res[-1] if res else None


def numeric_match(p, g):
    if p is None or g is None:
        return False
    for q in (p, p * 100, p / 100):
        if abs(q - g) <= 1e-2 or abs(q - g) / max(abs(g), 1e-9) <= 1e-3:
            return True
    return False


def load(path):
    rows = json.load(open(path, encoding="utf-8"))
    out = []
    for ex in rows:
        qa = ex.get("qa", {})
        exe = qa.get("exe_ans")
        if not isinstance(exe, (int, float)):
            continue
        out.append({"program": qa.get("program", ""), "table": ex.get("table", []),
                    "gold": float(exe), "op": (qa.get("program", "") or "none").split("(")[0]})
    return out


SYSTEMS = {
    "full_solver": lambda it: execute(it["program"], it["table"]),
    "no_table_ops": lambda it: execute(it["program"], it["table"], skip_table_ops=True),
    "broken_subtract": lambda it: execute(it["program"], it["table"], break_subtract=True),
}


def evaluate(items):
    cats = sorted({it["op"] for it in items})
    matrix, overall = {}, {}
    for name, fn in SYSTEMS.items():
        by_cat, allv = defaultdict(list), []
        for it in items:
            ok = numeric_match(fn(it), it["gold"])
            by_cat[it["op"]].append(ok)
            allv.append(ok)
        matrix[name] = {c: round(mean(by_cat[c]), 4) if by_cat[c] else 0.0 for c in cats}
        overall[name] = round(mean(allv), 4)
    return cats, matrix, overall


def regression_gate(matrix, baseline, candidate, threshold=0.03):
    rows, failed = [], False
    for cat in matrix[baseline]:
        b, c = matrix[baseline][cat], matrix[candidate][cat]
        d = round(c - b, 4)
        status = "REGRESSION" if d < -threshold else ("improved" if d > threshold else "ok")
        failed = failed or status == "REGRESSION"
        rows.append((cat, b, c, d, status))
    return (not failed), rows


def main():
    os.makedirs(OUT, exist_ok=True)
    items = load(DATA)
    cats, matrix, overall = evaluate(items)
    print(f"Evaluated {len(SYSTEMS)} systems on {len(items)} questions.\nOverall:", overall)

    names = list(SYSTEMS)
    M = np.array([[matrix[n][c] for c in cats] for n in names])
    fig, ax = plt.subplots(figsize=(max(7, len(cats) * 0.95), 3.2))
    im = ax.imshow(M, cmap="BuGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(cats)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if M[i, j] > 0.6 else "black")
    ax.set_title("Accuracy by system and question type")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "heatmap.png"), dpi=140)
    plt.close(fig)

    gate_lines, gate_results = [], {}
    for candidate in ("no_table_ops", "broken_subtract"):
        passed, rows = regression_gate(matrix, "full_solver", candidate)
        gate_results[candidate] = passed
        gate_lines += [f"### Regression gate: {candidate} vs full_solver (threshold 3%)", "",
                       f"**Result: {'PASS' if passed else 'FAIL'}**", "",
                       "| question type | baseline | candidate | delta | status |",
                       "|---|---|---|---|---|"]
        for cat, b, c, d, s in rows:
            gate_lines.append(f"| {cat} | {b:.2f} | {c:.2f} | {d:+.2f} | {s} |")
        gate_lines.append("")
    open(os.path.join(OUT, "regression_gate.md"), "w").write("\n".join(gate_lines))
    print("\n".join(gate_lines))
    json.dump({"n": len(items), "overall": overall, "matrix": matrix,
               "gate_results": gate_results},
              open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print(f"\nFigures and gate written to {OUT}/")


if __name__ == "__main__":
    main()
