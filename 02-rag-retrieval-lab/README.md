# 02 - RAG Retrieval Lab

**Before you blame the model for a wrong RAG answer, was the right evidence even
retrieved? This lab measures that.**

## Problem

Retrieval is the ceiling on every RAG system. If the supporting evidence never lands in
the model's context, no model, however strong, can answer from it. Yet when the answer
is wrong people blame the model, and most demos never even report whether retrieval
found the evidence.

## Goal

Separate retrieval quality from answer quality, and measure it on your own data instead
of trusting a popular default.

## Approach

Compare four offline retrievers on 300 real FinQA questions, scored against the
annotated gold evidence by recall@k (was the gold evidence in the top k?) and mean
reciprocal rank (how high was the first correct piece?):

- **TF-IDF (word)** and **TF-IDF (char 3-5)**, classic sparse lexical retrieval,
- **BM25**, the lexical default most RAG stacks start from, and
- **Dense (LSA)**, a dense vector retriever: TF-IDF compressed with truncated SVD
  into an embedding space, then cosine nearest-neighbor. It is model-free so the
  lab still runs with no downloads, but it has the exact shape of a transformer
  embedding retriever (embed, then cosine top-k), so sentence-transformers drop in
  as a one-function change.

## Impact

Two findings worth more than the headline number. First, **TF-IDF beats the BM25
default here by about 15 points of recall@5** (0.75 vs 0.60), a ceiling no amount of
model tuning could recover. Second, and less expected, **the dense vector retriever
ties the best sparse one rather than beating it** (0.75 recall@5, 0.63 MRR). On a
corpus dense with specific numbers, tickers, and line items, exact lexical matching
is genuinely hard to beat, and reaching for embeddings by reflex would have added
cost and complexity for no gain. The lasting lesson outlives the numbers: measure
retrieval on your own corpus every time, and let the data, not the trend, decide
whether you need dense retrieval.

## Results (n = 300)

| Retriever | recall@1 | recall@3 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|---|
| TF-IDF (word) | 0.33 | 0.60 | 0.75 | 0.88 | 0.63 |
| BM25 | 0.29 | 0.49 | 0.60 | 0.75 | 0.55 |
| TF-IDF (char 3-5) | 0.32 | 0.54 | 0.69 | 0.80 | 0.60 |
| Dense (LSA) | 0.33 | 0.60 | 0.75 | 0.87 | 0.63 |

![recall@k](figures/recall_at_k.png)
![mrr](figures/mrr.png)

## What this shows

- **Recall@5 of 0.75** for the best retriever means a quarter of the time the
  gold evidence is not even in the top 5. That is a ceiling on any RAG answer, no
  matter how good the model is, and it is the number most demos never report.
- **BM25 underperforms TF-IDF here.** BM25 is the usual lexical default, but on
  short questions over financial tables and text, cosine TF-IDF ranked gold
  evidence higher. Measure on your own data rather than assume the default wins.
- **Dense vectors did not beat sparse here.** The LSA retriever matched TF-IDF but
  did not pass it. Dense retrieval shines when wording varies and meaning matters;
  this corpus rewards matching exact figures and terms, so lexical methods hold. The
  point is not that embeddings are useless, it is that you test before you adopt.
- **The gap between recall@1 and recall@10** is the budget-versus-noise tradeoff:
  larger k lifts recall but puts more distractors in the model's context.

## Run it

```bash
pip install scikit-learn matplotlib rank_bm25
python retrieval_lab.py
```

Uses `../data/finqa_dev300.json` (a real slice of the FinQA dev set). No API, no
model download.
