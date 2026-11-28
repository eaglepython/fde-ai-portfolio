"""Domain transfer: the same harness on healthcare (PubMedQA).

The finance projects all run on FinQA. This one shows the point of a
domain-agnostic design: the same ideas (map a dataset into a common schema,
retrieve evidence, profile data quality, evaluate a baseline, break results down)
transfer to a completely different domain with only the judge changing.

PubMedQA is expert-labeled biomedical question answering over paper abstracts,
with a yes / no / maybe decision. Finance was numeric, so the judge was numeric
matching; healthcare is classification, so the judge is label matching. Nothing
else about the approach changes.

Run: python healthcare_transfer.py
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data", "pubmedqa_sample.json")
OUT = os.path.join(HERE, "figures")
BLUE, TEAL, VIOLET, AMBER = "#2F6DB5", "#2E9E83", "#8E6FD0", "#E0A33E"
LABELS = ["yes", "no", "maybe"]


def load(path):
    raw = json.load(open(path, encoding="utf-8"))
    items = []
    for ex in raw.values():
        contexts = ex.get("CONTEXTS", []) or []
        items.append({
            "q": ex.get("QUESTION", ""),
            "contexts": contexts,
            "gold": ex.get("final_decision", ""),
            "n_ctx": len(contexts),
            "ctx_words": sum(len(c.split()) for c in contexts),
        })
    return items


# ----- retrieval (same idea as the finance projects) -----
def rank_contexts(question, contexts):
    ql = set(re.findall(r"[a-z]+", question.lower()))
    scored = [(len(ql & set(re.findall(r"[a-z]+", c.lower()))), i) for i, c in enumerate(contexts)]
    return [i for _, i in sorted(scored, reverse=True)]


# ----- classification baseline (the judge changes; the harness does not) -----
NEG = re.compile(r"\b(no|not|did not|does not|were not|was not|failed|absence|"
                 r"no significant|no difference|unable|cannot|insufficient)\b")
HEDGE = re.compile(r"\b(may|might|unclear|suggest|possible|could|uncertain|remains)\b")


def baseline_predict(item):
    """Lexical heuristic over the concluding context. Honest, weak reference."""
    text = (item["contexts"][-1] if item["contexts"] else "").lower()
    neg = len(NEG.findall(text))
    hedge = len(HEDGE.findall(text))
    if hedge >= 2 and neg == 0:
        return "maybe"
    if neg >= 2:
        return "no"
    return "yes"


def majority_predict(_item, majority="yes"):
    return majority


def confusion(items, predict):
    idx = {l: i for i, l in enumerate(LABELS)}
    M = np.zeros((3, 3), dtype=int)
    for it in items:
        if it["gold"] in idx:
            M[idx[it["gold"]], idx[predict(it)]] += 1
    return M


def accuracy(M):
    return M.trace() / M.sum() if M.sum() else 0.0


def main():
    os.makedirs(OUT, exist_ok=True)
    items = load(DATA)
    dist = Counter(it["gold"] for it in items)
    print(f"PubMedQA domain-transfer run: {len(items)} items. Class balance: {dict(dist)}")

    # retrieval sanity: how often is the top-ranked context the first (abstract lead)?
    top_is_lead = sum(1 for it in items if it["contexts"] and
                      rank_contexts(it["q"], it["contexts"])[0] == 0) / len(items)

    M_base = confusion(items, baseline_predict)
    M_maj = confusion(items, majority_predict)
    acc_base, acc_maj = accuracy(M_base), accuracy(M_maj)
    per_class = {LABELS[i]: round(M_base[i, i] / max(M_base[i].sum(), 1), 3) for i in range(3)}
    print(f"Majority baseline accuracy: {acc_maj:.1%}")
    print(f"Lexical baseline accuracy:  {acc_base:.1%}  per-class recall: {per_class}")
    print(f"Retrieval: top context is the abstract lead {top_is_lead:.0%} of the time")

    # figures
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].bar(LABELS, [dist[l] for l in LABELS], color=[TEAL, AMBER, VIOLET])
    axes[0].set_title("PubMedQA class balance")
    im = axes[1].imshow(M_base, cmap="Blues")
    axes[1].set_xticks(range(3)); axes[1].set_xticklabels(LABELS)
    axes[1].set_yticks(range(3)); axes[1].set_yticklabels(LABELS)
    axes[1].set_xlabel("predicted"); axes[1].set_ylabel("gold")
    axes[1].set_title(f"Lexical baseline confusion (acc {acc_base:.0%})")
    for i in range(3):
        for j in range(3):
            axes[1].text(j, i, M_base[i, j], ha="center", va="center",
                         color="white" if M_base[i, j] > M_base.max() * 0.6 else "black", fontsize=9)
    axes[2].hist([it["ctx_words"] for it in items], bins=20, color=BLUE, edgecolor="white")
    axes[2].set_title("Context length (words)")
    for ax in (axes[0], axes[2]):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "healthcare.png"), dpi=140)
    plt.close(fig)

    json.dump({
        "n": len(items), "class_balance": dict(dist),
        "majority_accuracy": round(acc_maj, 4),
        "lexical_baseline_accuracy": round(acc_base, 4),
        "per_class_recall": per_class,
        "retrieval_top_is_lead": round(top_is_lead, 3),
    }, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print(f"\nFigures written to {OUT}/")


if __name__ == "__main__":
    main()
