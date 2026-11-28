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

## Problem

Shipping an LLM agent is easy. Knowing whether it is good enough to put in front of a
real user is not. Most demos skip the two things that actually tell you: an evaluation
harness that measures the agent against ground truth and shows where it fails, and a
data-curation pipeline that catches the weak items in your training and evaluation sets
before they poison your metrics.

## Goal

One reusable, trustworthy way to answer "is this system good enough, and is it getting
better or worse" on every change, instead of eyeballing a one-off demo.

## Approach

A domain-agnostic evaluation and curation core, with financial QA (FinQA) as the worked
example because it ships gold answers, reasoning programs, and gold evidence, so every
number here is checkable rather than hand-waved. Retrieval, pluggable agents, a
deterministic numeric judge plus optional LLM-as-judge, a question taxonomy,
failure-mode analysis, and data-quality curation, all packaged with tests, CI, Docker, a
CLI, and a Streamlit dashboard. It runs with no API access and no model downloads; plug
in OpenAI, Anthropic, or any callable to grade a real model.

## Impact

The oracle agent scores 100%, which proves the judge and the plumbing are sound before
any real model is trusted against them. This is the foundation the other five projects
build on, and a reusable backbone for judging whether any LLM system is fit to ship, in
any domain, that keeps paying off long after a specific model is swapped out.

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

## Run a real model

The default runs use the oracle (which validates the judge) and transparent
baselines, so the whole harness works offline with no API key. To score a real
model, point the `llm` agent at a provider. The end-to-end path (prompt building,
the model call, answer parsing, judging) is covered by a test,
`test_llm_agent_end_to_end`, so you know the wiring is sound before you spend a
token.

Hosted API:

```bash
export OPENAI_API_KEY=sk-...        # or ANTHROPIC_API_KEY
python -m agenteval.cli evaluate --data data/sample/dev_sample.json --agent llm --provider openai
```

A real open-weights model on your own GPU, no API key, via any OpenAI-compatible
server (Ollama, vLLM, LM Studio, llama.cpp):

```bash
ollama run llama3.1                 # serves an OpenAI-compatible API on :11434
export OPENAI_BASE_URL=http://localhost:11434/v1
export LOCAL_MODEL=llama3.1
python -m agenteval.cli evaluate --data data/sample/dev_sample.json --agent llm --provider local
```

Or in code:

```python
from agenteval.datasets.finqa import FinQAAdapter
from agenteval.agents import LLMAgent
from agenteval.providers import openai_provider, anthropic_provider, local_provider
from agenteval.evaluate import evaluate

examples = FinQAAdapter().load("data/sample/dev_sample.json")
agent = LLMAgent(openai_provider("gpt-4o-mini"))   # or local_provider("llama3.1")
print(evaluate(examples, agent, k=5)["summary"])
```

**What to expect.** FinQA is hard: human experts reach about 91% execution
accuracy in the original FinQA paper, and strong general models score well below
that. For current per-model numbers, see the published leaderboards
([HELM Finance](https://nlp.stanford.edu/helm/finance/) and the
[Open FinLLM Leaderboard](https://huggingface.co/blog/leaderboard-finbench))
rather than any figure baked into this repo, since a real model's score depends
on the model, the prompt, and the retrieval you give it. That is exactly why the
harness exists: so the number you report is one you measured, not one you
borrowed.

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
