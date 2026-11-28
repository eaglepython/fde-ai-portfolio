<div align="center">

# Agent Eval Harness

**A general-purpose harness for evaluating and curating retrieval-augmented LLM agents.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-8_passing-2E9E83?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-2F6DB5?style=flat-square)
![No API required](https://img.shields.io/badge/runs_with-no_API-8E6FD0?style=flat-square)

Demonstrated on financial QA (FinQA). Domain-agnostic core; extend to any domain by writing one adapter.

</div>

---

## Why this exists

Shipping an LLM agent is easy. Knowing whether it is good enough to put in front of
a partner is not. That takes two things most demos skip: a real **evaluation harness**
that measures the agent against ground truth and breaks the result down by where it
fails, and a **data-curation pipeline** that finds the weak items in your training and
evaluation sets before they poison your metrics.

This project is both, built to be reused. The core is domain-agnostic; financial QA is
the worked example because FinQA ships gold answers, reasoning programs, and gold
evidence, which makes every number here checkable rather than hand-waved.

It is deliberately runnable with **no API access and no model downloads**: a transparent
heuristic baseline and a deterministic numeric judge let the whole pipeline run on real
data out of the box. Plug in OpenAI, Anthropic, or any callable to evaluate a real model.

## What it demonstrates

| Capability | Where |
|---|---|
| Retrieval-augmented generation (RAG) | `retrieval.py`, measured by recall@k against gold evidence |
| Agentic answering with pluggable models | `agents.py` (baseline, oracle, LLM) |
| Evaluation harness with ground-truth scoring | `evaluate.py`, `judge.py` |
| Question taxonomy and failure-mode analysis | `taxonomy.py` |
| Data-quality curation and human-in-the-loop export | `curation.py` (Argilla-compatible JSONL) |
| Production packaging | tests, CI, Docker, CLI, Streamlit dashboard |
| Domain extensibility | `datasets/` adapter protocol |

## Results on real FinQA data

Run on a 60-item real slice of the FinQA dev set (`data/sample/`), no API:

| Metric | Value | Reading |
|---|---|---|
| Retrieval recall@5 | **77%** | TF-IDF retrieval finds most of the gold evidence |
| Oracle execution accuracy | **100%** | confirms the judge and harness are correct |
| Baseline execution accuracy | **5%** | the heuristic baseline is weak on purpose; it is a reference point, reported straight |
| Data-quality items flagged | **8 / 60** | mostly answer-text vs executed-answer mismatches |

The point is not the baseline score. The point is a harness that tells you *where* an
agent fails (by question type and failure mode) and *which* data items you cannot trust.
Swap the baseline for a real model and the same harness grades it.

![report](reports/sample/figures.png)

## Quickstart

```bash
pip install -e ".[app,dev]"

# evaluate an agent on the shipped real sample (no API needed)
python -m agenteval.cli evaluate --data data/sample/dev_sample.json --agent baseline --out reports

# oracle run validates the harness end to end
python -m agenteval.cli evaluate --data data/sample/dev_sample.json --agent oracle

# score data quality and export flagged items for human review
python -m agenteval.cli curate --data data/sample/dev_sample.json --out reports

# interactive dashboard
PYTHONPATH=src streamlit run app/streamlit_app.py

# tests
PYTHONPATH=src python -m pytest -q
```

Get the full FinQA dataset (optional): `bash scripts/get_data.sh`.

## Plug in a real model

```python
from agenteval.datasets.finqa import FinQAAdapter
from agenteval.agents import LLMAgent
from agenteval.providers import openai_provider   # or anthropic_provider
from agenteval.evaluate import evaluate

examples = FinQAAdapter().load("data/sample/dev_sample.json")
agent = LLMAgent(openai_provider("gpt-4o-mini"))   # reads OPENAI_API_KEY
print(evaluate(examples, agent, k=5)["summary"])
```

## Extend to a new domain

Implement one method and the whole harness works unchanged:

```python
from agenteval.schema import Example, ContextUnit

class MyAdapter:
    name = "my_domain"
    def load(self, path, limit=None) -> list[Example]:
        # map your data into Example(question, context=[ContextUnit(...)],
        # gold_answer=..., gold_evidence=[uid, ...], meta={...})
        ...
```

## Architecture

```
datasets/            dataset adapters (FinQA included) -> domain-agnostic Example
  finqa.py           maps FinQA into Example
  finqa_program.py   parser + executor for FinQA reasoning programs
retrieval.py         TF-IDF retriever + recall@k
agents.py            baseline / oracle / LLM agents (pluggable provider)
judge.py             deterministic numeric judge + optional LLM-as-judge rubric
taxonomy.py          question types and failure modes
evaluate.py          the harness: run, score, aggregate
curation.py          data-quality checks + Argilla export
report.py            markdown + figures
cli.py / app/        CLI and Streamlit dashboard
```

## Honest notes

- Results run on real public FinQA data; the heuristic baseline is a transparent
  reference, not a strong model, and is reported as such.
- The harness runs with no API; the LLM agent and LLM judge are optional and only
  execute when you supply a provider and key.
- FinQA is an MIT-licensed research dataset (Chen et al., 2021). This is a research and
  engineering project, not financial advice.

## License

MIT.
