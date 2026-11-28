# 06 - Domain Transfer: the Harness on Healthcare

The five finance projects all run on FinQA. This one makes the case that the
approach is not finance-specific: the same pipeline (map a dataset into a common
schema, retrieve evidence, profile the data, evaluate a baseline, break the
results down) transfers to healthcare with only the judge changing.

**Dataset:** PubMedQA, expert-labeled biomedical question answering over paper
abstracts, with a yes / no / maybe decision (https://github.com/pubmedqa/pubmedqa).

**What changes from the finance projects:** finance answers are numbers, so the
judge was numeric matching. Healthcare answers are labels, so the judge is label
matching with a confusion matrix. The adapter, retrieval, profiling, and
evaluation structure are the same.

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

Two things an FDE interviewer cares about. First, **domain transfer**: the finance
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
