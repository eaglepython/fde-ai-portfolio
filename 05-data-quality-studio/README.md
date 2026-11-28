# 05 - Data Quality and Taxonomy Studio

Training and evaluation data is only as good as its weakest items. Before you
train or benchmark on a dataset, profile it: what is in it, how clean it is, and
what is duplicated. This tool does all three on real FinQA data and exports the
suspect items ready for human review in Argilla.

## What it profiles (n = 300)

- **Taxonomy:** every item is classified by operation and evidence type.
  Operations: divide 118, subtract 115, add 34, multiply 18, table ops 13.
  Evidence: table 186, hybrid 52, text 62.
- **Quality:** five automated checks flag **28 items (9%)**, almost all
  `answer_text_mismatch` (the written answer disagrees with the executed answer),
  plus a couple of non-numeric answers. Mean quality score 0.98.
- **Duplication:** **18 near-duplicate question pairs** (cosine >= 0.85), the
  kind of overlap that inflates a benchmark if train and test share them.

![profile](figures/profile.png)

## Why this matters

A dataset you did not profile is a dataset you do not understand. The
`answer_text_mismatch` flags here are real: FinQA items where the human-written
answer string and the executed program answer disagree, which would quietly
corrupt any metric computed against the wrong one. Catching those, and the
duplicate questions, before training or evaluation is exactly the "data quality
and taxonomy design" work that a data-centric AI team lives on.

## Human-in-the-loop export

Flagged items are written to an Argilla-compatible JSONL
(`figures/argilla_review.jsonl`) with their flags and taxonomy attached, so a
reviewer can accept, correct, or drop each one. That is the handoff from
automated profiling to human curation.

## Run it

```bash
pip install scikit-learn matplotlib
python quality_studio.py
```

## Why it matters for production

This is the data-intelligence layer: taxonomy for coverage, quality checks for
trust, duplicate detection for honest evaluation, and a clean export for human
review. It is domain-agnostic; point it at any question-answer dataset and it
profiles it the same way.
