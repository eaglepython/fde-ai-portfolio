"""RAG Retrieval Lab: how much does the retriever matter?

Retrieval is the quiet half of RAG. Before you blame the model for a wrong
answer, you have to know whether the right evidence was even in the context. This
lab compares three retrievers on real FinQA questions and measures recall@k and
mean reciprocal rank against the gold evidence, then reports the numbers as
curves and tables.

Retrievers compared (all offline, no API, no model download):
  - TF-IDF (word)        classic sparse lexical retrieval
  - BM25                 the strong lexical baseline most RAG stacks start from
  - TF-IDF (char n-gram) robust to tokenization and number formatting
  - Dense (LSA)          dense vector retrieval: TF-IDF reduced with truncated
                         SVD, then cosine nearest-neighbor in the embedding space

The dense retriever is deliberately model-free so the whole lab still runs with
no downloads, but it is structured exactly like a transformer-embedding retriever
(embed, then cosine top-k), so swapping in sentence-transformers is a one-function
change. This lets the lab answer the question that actually matters in practice:
does moving from sparse lexical matching to dense vectors help on this corpus?

Run: python retrieval_lab.py
"""
from __future__ import annotations

import json
import os
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import Normalizer

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data", "finqa_dev300.json")
OUT = os.path.join(HERE, "figures")
BLUE, TEAL, VIOLET, AMBER = "#2F6DB5", "#2E9E83", "#8E6FD0", "#E0A33E"


def load(path):
    rows = json.load(open(path, encoding="utf-8"))
    items = []
    for ex in rows:
        qa = ex.get("qa", {})
        gold = list((qa.get("gold_inds") or {}).keys())
        if not gold:
            continue
        pre, post = ex.get("pre_text", []), ex.get("post_text", [])
        table = ex.get("table", [])
        units = []
        for i, t in enumerate(pre):
            units.append((f"text_{i}", t))
        for j, t in enumerate(post):
            units.append((f"text_{len(pre)+j}", t))
        for r in range(len(table)):
            units.append((f"table_{r}", " ".join(table[r])))
        items.append({"q": qa.get("question", ""), "units": units, "gold": gold})
    return items


def rank_tfidf(query, units, analyzer="word", ngram=(1, 1)):
    corpus = [t for _, t in units]
    vec = TfidfVectorizer(stop_words="english" if analyzer == "word" else None,
                          analyzer=analyzer, ngram_range=ngram)
    try:
        m = vec.fit_transform(corpus + [query])
    except ValueError:
        return [u for u, _ in units]
    sims = cosine_similarity(m[-1], m[:-1]).ravel()
    order = sims.argsort()[::-1]
    return [units[i][0] for i in order]


def rank_bm25(query, units):
    tokens = [t.lower().split() for _, t in units]
    bm = BM25Okapi(tokens)
    scores = bm.get_scores(query.lower().split())
    order = sorted(range(len(units)), key=lambda i: -scores[i])
    return [units[i][0] for i in order]


def rank_dense_lsa(query, units, dim=128):
    """Dense vector retrieval via LSA.

    Build TF-IDF vectors, compress them with truncated SVD into a dense
    embedding space, then rank candidates by cosine similarity to the query
    embedding. This is the same shape as a transformer-embedding retriever
    (embed -> cosine top-k); only the embedder differs. No external model.
    """
    corpus = [t for _, t in units]
    vec = TfidfVectorizer(stop_words="english")
    try:
        X = vec.fit_transform(corpus + [query])
    except ValueError:
        return [u for u, _ in units]
    k = min(dim, X.shape[1] - 1, X.shape[0] - 1)
    if k < 2:
        sims = cosine_similarity(X[-1], X[:-1]).ravel()
    else:
        svd = TruncatedSVD(n_components=k, random_state=0)
        Z = Normalizer(copy=False).fit_transform(svd.fit_transform(X))
        sims = cosine_similarity(Z[-1:], Z[:-1]).ravel()
    order = sims.argsort()[::-1]
    return [units[i][0] for i in order]


def recall_at_k(ranked, gold, k):
    top = set(ranked[:k])
    return sum(1 for g in gold if g in top) / len(gold)


def mrr(ranked, gold):
    for rank, uid in enumerate(ranked, 1):
        if uid in gold:
            return 1.0 / rank
    return 0.0


def evaluate(items):
    methods = {
        "TF-IDF (word)": lambda q, u: rank_tfidf(q, u, "word", (1, 1)),
        "BM25": rank_bm25,
        "TF-IDF (char 3-5)": lambda q, u: rank_tfidf(q, u, "char_wb", (3, 5)),
        "Dense (LSA)": rank_dense_lsa,
    }
    ks = [1, 2, 3, 5, 8, 10]
    results = {m: {"recall": {k: [] for k in ks}, "mrr": []} for m in methods}
    for it in items:
        for m, fn in methods.items():
            ranked = fn(it["q"], it["units"])
            for k in ks:
                results[m]["recall"][k].append(recall_at_k(ranked, it["gold"], k))
            results[m]["mrr"].append(mrr(ranked, it["gold"]))
    summary = {}
    for m in methods:
        summary[m] = {
            "recall@k": {k: round(mean(results[m]["recall"][k]), 4) for k in ks},
            "mrr": round(mean(results[m]["mrr"]), 4),
        }
    return ks, summary


def main():
    os.makedirs(OUT, exist_ok=True)
    items = load(DATA)
    ks, summary = evaluate(items)
    print(f"Evaluated {len(items)} FinQA questions with annotated gold evidence.\n")

    # recall@k curves
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for (m, color) in zip(summary, (BLUE, TEAL, VIOLET, AMBER)):
        ax.plot(ks, [summary[m]["recall@k"][k] for k in ks], marker="o", label=m, color=color)
    ax.set_xlabel("k (documents retrieved)")
    ax.set_ylabel("recall@k (gold evidence found)")
    ax.set_title(f"Retrieval recall@k on FinQA (n={len(items)})")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "recall_at_k.png"), dpi=140)
    plt.close(fig)

    # MRR bar
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    names = list(summary)
    ax.bar(names, [summary[m]["mrr"] for m in names], color=[BLUE, TEAL, VIOLET, AMBER])
    ax.set_ylabel("mean reciprocal rank")
    ax.set_title("MRR by retriever")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "mrr.png"), dpi=140)
    plt.close(fig)

    json.dump({"n": len(items), "summary": summary},
              open(os.path.join(OUT, "summary.json"), "w"), indent=2)

    # markdown table
    lines = ["| Retriever | recall@1 | recall@3 | recall@5 | recall@10 | MRR |",
             "|---|---|---|---|---|---|"]
    for m in summary:
        r = summary[m]["recall@k"]
        lines.append(f"| {m} | {r[1]:.2f} | {r[3]:.2f} | {r[5]:.2f} | {r[10]:.2f} | {summary[m]['mrr']:.2f} |")
    open(os.path.join(OUT, "table.md"), "w").write("\n".join(lines))
    print("\n".join(lines))
    print(f"\nFigures written to {OUT}/")


if __name__ == "__main__":
    main()
