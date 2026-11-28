# 02 - RAG Retrieval Lab

**Question:** before you blame the model for a wrong RAG answer, was the right
evidence even retrieved? This lab measures that.

It compares three offline retrievers on 300 real FinQA questions and scores them
against the annotated gold evidence, using recall@k (did we retrieve the gold
evidence in the top k?) and mean reciprocal rank (how high was the first correct
piece?).

## Results (n = 300)

| Retriever | recall@1 | recall@3 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|---|
| TF-IDF (word) | 0.33 | 0.60 | 0.75 | 0.88 | 0.63 |
| BM25 | 0.29 | 0.49 | 0.60 | 0.75 | 0.55 |
| TF-IDF (char 3-5) | 0.32 | 0.54 | 0.69 | 0.80 | 0.60 |

![recall@k](figures/recall_at_k.png)
![mrr](figures/mrr.png)

## What this shows

- **Recall@5 of 0.75** for the best retriever means a quarter of the time the
  gold evidence is not even in the top 5. That is a ceiling on any RAG answer, no
  matter how good the model is, and it is the number most demos never report.
- **BM25 underperforms TF-IDF here.** That is worth stating plainly: BM25 is the
  usual lexical default, but on short questions over financial tables and text,
  cosine TF-IDF ranked gold evidence higher. The lesson is to measure on your own
  data rather than assume the popular default wins.
- **The gap between recall@1 and recall@10** is the budget-versus-noise tradeoff:
  larger k lifts recall but puts more distractors in the model's context.

## Run it

```bash
pip install scikit-learn matplotlib rank_bm25
python retrieval_lab.py
```

Uses `../data/finqa_dev300.json` (a real slice of the FinQA dev set). No API, no
model download.

## Why it matters for production

Separating retrieval quality from answer quality is the first move in debugging a
RAG system. This lab is the template: swap in embedding retrievers or a reranker,
rerun, and you have an apples-to-apples comparison instead of a vibe.
