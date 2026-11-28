"""Turn an evaluation result into a markdown report and figures."""
from __future__ import annotations

import json
import os
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, TEAL, VIOLET, GREY = "#2F6DB5", "#2E9E83", "#8E6FD0", "#9AA6B2"


def _bar(ax, labels, values, title, color):
    ax.bar(range(len(labels)), values, color=color)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)


def write_report(result: Dict, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    s = result["summary"]

    # figures
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    op = s["accuracy_by_op_type"]
    _bar(axes[0], list(op.keys()), list(op.values()), "Accuracy by question type", BLUE)
    fm = s["failure_modes"]
    axes[1].bar(range(len(fm)), list(fm.values()), color=TEAL)
    axes[1].set_xticks(range(len(fm)))
    axes[1].set_xticklabels(list(fm.keys()), rotation=30, ha="right", fontsize=8)
    axes[1].set_title("Failure modes", fontsize=10)
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig_path = os.path.join(out_dir, "figures.png")
    fig.savefig(fig_path, dpi=130)
    plt.close(fig)

    json.dump(s, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)

    acc = s["execution_accuracy"]
    rec = s["retrieval_recall_at_k"]
    lines = [
        "# Evaluation report",
        "",
        f"- Dataset size: **{s['dataset_size']}**",
        f"- Agent: **{s['agent']}**  |  Retriever: **{s['retriever']}** (k={s['k']})  |  Judge: **{s['judge']}**",
        f"- Execution accuracy: **{acc:.1%}**",
        f"- Retrieval recall@{s['k']}: **{rec:.1%}**" if rec is not None else "- Retrieval recall: n/a",
        "",
        "## Accuracy by question type",
        "",
        "| Question type | Accuracy |",
        "|---|---|",
    ]
    for kk, vv in s["accuracy_by_op_type"].items():
        lines.append(f"| {kk} | {vv:.1%} |")
    lines += ["", "## Accuracy by evidence type", "", "| Evidence | Accuracy |", "|---|---|"]
    for kk, vv in s["accuracy_by_evidence_type"].items():
        lines.append(f"| {kk} | {vv:.1%} |")
    lines += ["", "## Failure modes", "", "| Mode | Count |", "|---|---|"]
    for kk, vv in s["failure_modes"].items():
        lines.append(f"| {kk} | {vv} |")
    lines += ["", "![figures](figures.png)", ""]

    path = os.path.join(out_dir, "report.md")
    open(path, "w", encoding="utf-8").write("\n".join(lines))
    return path
