"""Data Quality and Taxonomy Studio.

Training and evaluation data is only as good as its weakest items, so before you
train or benchmark on a dataset you should profile it: what is in it (taxonomy),
how clean is it (quality checks), and what is duplicated or leaking. This tool
does all three on real FinQA data and exports the suspect items in a schema ready
for human review in Argilla.

Run: python quality_studio.py
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data", "finqa_dev300.json")
OUT = os.path.join(HERE, "figures")
BLUE, TEAL, VIOLET, AMBER = "#2F6DB5", "#2E9E83", "#8E6FD0", "#E0A33E"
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
    return (-v if neg else v) / (100 if pct else 1)


def execute(program):
    if not program:
        return None
    res = []
    for m in re.finditer(r"([a-z_]+)\(([^()]*)\)", program):
        op, args = m.group(1), [x.strip() for x in m.group(2).split(",") if x.strip()]
        def rv(a):
            if a.startswith("#"):
                i = int(a[1:]); return res[i] if 0 <= i < len(res) else None
            return CONSTS.get(a, parse_number(a))
        try:
            if op in ("add", "subtract", "multiply", "divide"):
                a, b = rv(args[0]), rv(args[1])
                if a is None or b is None:
                    return None
                r = {"add": a + b, "subtract": a - b, "multiply": a * b,
                     "divide": a / b if b else None}[op]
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
    return any(abs(q - g) <= 1e-2 or abs(q - g) / max(abs(g), 1e-9) <= 1e-3
               for q in (p, p * 100, p / 100))


def load(path):
    rows = json.load(open(path, encoding="utf-8"))
    out = []
    for ex in rows:
        qa = ex.get("qa", {})
        prog = qa.get("program", "") or ""
        gold_inds = list((qa.get("gold_inds") or {}).keys())
        exe = qa.get("exe_ans")
        ev = ("hybrid" if any(i.startswith("table_") for i in gold_inds)
              and any(i.startswith("text_") for i in gold_inds)
              else "table" if any(i.startswith("table_") for i in gold_inds)
              else "text" if any(i.startswith("text_") for i in gold_inds) else "none")
        out.append({
            "q": qa.get("question", ""), "program": prog,
            "op": prog.split("(")[0] if prog else "none",
            "evidence": ev, "hops": len([s for s in prog.split("),") if s.strip()]),
            "gold": float(exe) if isinstance(exe, (int, float)) else None,
            "gold_inds": gold_inds, "answer_text": str(qa.get("answer", "")),
        })
    return out


def quality_flags(it):
    f = []
    if not it["gold_inds"]:
        f.append("missing_evidence")
    if it["gold"] is None:
        f.append("non_numeric_answer")
    if len(it["q"].split()) < 4:
        f.append("short_question")
    pe = execute(it["program"])
    if pe is not None and it["gold"] is not None and not numeric_match(pe, it["gold"]):
        f.append("program_answer_mismatch")
    at = parse_number(it["answer_text"])
    if at is not None and it["gold"] is not None and not numeric_match(at, it["gold"]):
        f.append("answer_text_mismatch")
    return f


def near_duplicates(items, thr=0.85):
    qs = [it["q"] for it in items]
    vec = TfidfVectorizer(stop_words="english")
    m = vec.fit_transform(qs)
    sims = cosine_similarity(m)
    pairs = []
    for i in range(len(qs)):
        for j in range(i + 1, len(qs)):
            if sims[i, j] >= thr:
                pairs.append((i, j, round(float(sims[i, j]), 3)))
    return sorted(pairs, key=lambda p: -p[2])


def main():
    os.makedirs(OUT, exist_ok=True)
    items = load(DATA)

    op_counts = Counter(it["op"] for it in items)
    ev_counts = Counter(it["evidence"] for it in items)
    hop_counts = Counter(min(it["hops"], 3) for it in items)
    flag_counts = Counter()
    scores = []
    weights = {"missing_evidence": 0.4, "program_answer_mismatch": 0.4,
               "non_numeric_answer": 0.3, "answer_text_mismatch": 0.2, "short_question": 0.1}
    flagged = 0
    for it in items:
        fl = quality_flags(it)
        for x in fl:
            flag_counts[x] += 1
        if fl:
            flagged += 1
        scores.append(max(0.0, 1 - sum(weights.get(x, 0.1) for x in fl)))
    dups = near_duplicates(items)

    print(f"Profiled {len(items)} FinQA items.")
    print(f"  taxonomy (op): {dict(op_counts.most_common())}")
    print(f"  evidence: {dict(ev_counts)}")
    print(f"  flagged items: {flagged}  ({flagged/len(items):.0%})")
    print(f"  flag counts: {dict(flag_counts)}")
    print(f"  near-duplicate question pairs (>=0.85): {len(dups)}")
    print(f"  mean quality score: {sum(scores)/len(scores):.3f}")

    # figures: taxonomy composition, quality histogram, flags
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    ops = op_counts.most_common(8)
    axes[0].bar([o for o, _ in ops], [c for _, c in ops], color=BLUE)
    axes[0].set_title("Question taxonomy (operation)")
    axes[0].tick_params(axis="x", rotation=30, labelsize=8)
    axes[1].hist(scores, bins=12, color=TEAL, edgecolor="white")
    axes[1].set_title("Quality score distribution"); axes[1].set_xlabel("quality score")
    fl = flag_counts.most_common()
    axes[2].barh([f for f, _ in fl][::-1], [c for _, c in fl][::-1], color=AMBER)
    axes[2].set_title("Quality flags")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "profile.png"), dpi=140)
    plt.close(fig)

    # label-ready export (Argilla-compatible) for the flagged items
    exported = 0
    with open(os.path.join(OUT, "argilla_review.jsonl"), "w") as fh:
        for it in items:
            fl = quality_flags(it)
            if not fl:
                continue
            fh.write(json.dumps({
                "fields": {"question": it["q"], "proposed_answer": it["answer_text"]},
                "metadata": {"op": it["op"], "evidence": it["evidence"], "flags": fl},
            }) + "\n")
            exported += 1

    json.dump({
        "n": len(items), "taxonomy_op": dict(op_counts), "evidence": dict(ev_counts),
        "hops": {str(k): v for k, v in hop_counts.items()},
        "flagged": flagged, "flag_counts": dict(flag_counts),
        "near_duplicate_pairs": len(dups),
        "mean_quality": round(sum(scores) / len(scores), 3),
        "top_duplicates": [{"i": i, "j": j, "sim": s,
                            "qi": items[i]["q"], "qj": items[j]["q"]} for i, j, s in dups[:5]],
    }, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print(f"\nExported {exported} flagged items for review. Figures in {OUT}/")


if __name__ == "__main__":
    main()
