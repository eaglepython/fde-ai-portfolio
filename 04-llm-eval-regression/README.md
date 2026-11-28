# 04 - LLM Evaluation and Regression Suite

## Problem

A single overall accuracy number hides regressions. You change a prompt or a
model, the headline barely moves, and you have quietly broken one capability
while getting luckier on another. That is how teams ship broken capabilities
without noticing.

## Goal

Catch a broken capability before it merges, automatically, instead of trusting
one top-line score.

## Approach

Run several systems over the same benchmark, score them by question type, and
apply a regression gate you can put in CI. It fails a candidate if any category
drops against a baseline by more than a threshold, even when overall accuracy
looks fine.

## Impact

This is the difference between catching a broken capability in a pull request and
shipping it to users. The gate lets a team keep changing prompts and models over a
system's whole life without slowly eroding quality, and it runs unchanged on real
model outputs.

## Systems under test (n = 298)

To show the framework's behaviour with honest, separable numbers, the systems are
controlled solvers built on FinQA's gold reasoning programs:

| System | Overall accuracy | What it models |
|---|---|---|
| `full_solver` | 96% | a strong system (executes the gold program) |
| `no_table_ops` | 95% | same, but missing table-aggregation capability |
| `broken_subtract` | 58% | a change that broke subtraction |

![heatmap](figures/heatmap.png)

A real LLM-backed system registers the same way (a callable `item -> number`);
only the solver changes, not the framework.

## The regression gate in action

**`broken_subtract` vs `full_solver`: FAIL.** Overall accuracy is still 58%, but
the gate catches what matters:

| question type | baseline | candidate | delta | status |
|---|---|---|---|---|
| subtract | 1.00 | 0.10 | -0.90 | **REGRESSION** |
| divide | 0.98 | 0.92 | -0.06 | **REGRESSION** |
| multiply | 1.00 | 0.89 | -0.11 | **REGRESSION** |

**`no_table_ops` vs `full_solver`: FAIL.** Overall barely moves (95% vs 96%), but
the gate flags that table aggregations collapsed:

| question type | baseline | candidate | delta | status |
|---|---|---|---|---|
| table_max | 0.67 | 0.00 | -0.67 | **REGRESSION** |
| table_min | 1.00 | 0.00 | -1.00 | **REGRESSION** |

## What this shows

`no_table_ops` looks almost identical to the baseline at the top line, yet it has
lost an entire capability. Per-category gating is what catches that before it
ships, which is the difference between "our eval passed" and "our eval actually
protects the product."

## Run it

```bash
pip install scikit-learn matplotlib numpy
python eval_suite.py
```

## Why it matters for production

This is the piece that lets a team move from one-off experiments to a reliable,
repeatable workflow: every change runs the suite, and the gate blocks a merge that
regresses any slice. Point it at real model outputs and it works unchanged.
