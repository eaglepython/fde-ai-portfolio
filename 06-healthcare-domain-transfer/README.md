# 06 - Domain Transfer: the Harness on Healthcare

## Problem

Evaluation tooling that only works in one domain is throwaway, and a
healthy-looking accuracy number can hide a failure exactly where the stakes are
highest.

## Goal

Prove the approach is not finance-specific, and keep evaluation honest where a
wrong answer has real consequences.

## Approach

Plug a medical-QA dataset into the same pipeline (map into a common schema,
retrieve evidence, profile the data, evaluate a baseline, break the results down),
changing only the judge from numeric matching to label matching with a confusion
matrix. The adapter, retrieval, profiling, and evaluation structure stay the same.

**Dataset:** PubMedQA, expert-labeled biomedical question answering over paper
abstracts, with a yes / no / maybe decision (https://github.com/pubmedqa/pubmedqa).

## Impact

Moving the whole toolkit from finance to healthcare cost one adapter and a judge
swap, which is the payoff of a domain-agnostic design. And the confusion matrix
exposes a 58.7% baseline that never predicts "maybe" and misses two-thirds of
"no", exactly the kind of silent failure that hurts most in a clinical setting.

## Results (n = 600)

- **Class balance:** yes 339, no 189, maybe 72 (imbalanced, which matters).
- **Majority baseline:** 56.5% (predict "yes" every time).
- **Lexical baseline:** 58.7%, honestly only a little above majority. Its
  per-class recall tells the real story: 0.86 on "yes", 0.32 on "no", 0.00 on
  "maybe". The confusion matrix below makes the failure visible.
- **Retrieval:** the most query-relevant context is the abstract's lead section
  64% of the time, a quick sanity check that retrieval behaves.

![healthcare](figures/healthcare.png)

## What this shows

Two things that matter in practice. First, **domain transfer**: the finance
harness ran on healthcare data by writing one adapter and swapping the judge, which
is the payoff of a domain-agnostic design. Second, **honest evaluation under class
imbalance**: a 58.7% number looks fine until the confusion matrix shows the model
never predicts "maybe" and misses two-thirds of "no". That is precisely the kind
of hidden failure the evaluation discipline in these projects exists to surface.

## Run it

```bash
pip install matplotlib numpy
python healthcare_transfer.py
```

## Why it matters

This closes the loop on the portfolio: the same engineering serves both of my
focus domains, finance and healthcare, and the evaluation stays honest about where
a model is weak rather than hiding behind a single accuracy number.
