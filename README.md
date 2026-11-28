<div align="center">

# Forward-Deployed AI Engineering Portfolio

**Six focused projects on the engineering behind reliable LLM agents: evaluation, retrieval, agents, regression gating, and data quality, shown across finance and healthcare.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Runs offline](https://img.shields.io/badge/runs-offline,_real_data-2E9E83?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-2F6DB5?style=flat-square)

Joseph Bidias &nbsp;·&nbsp; [the7thsenselab.vercel.app](https://the7thsenselab.vercel.app/) &nbsp;·&nbsp; [github.com/eaglepython](https://github.com/eaglepython)

</div>

---

Anyone can get an LLM to answer a question in a demo. The part that actually
matters is making that answer reliable enough to put in front of real users, and
proving that it is. That takes evaluation you can trust, retrieval you can measure,
agents you can observe, a gate that stops regressions, and data you have actually
profiled. These six projects are each one of those pieces, built end to end on
**real public data** across finance and healthcare, and designed to run with **no
API key and no model download**, so every number here is reproducible and the
discipline outlasts any single model.

## The projects

| # | Project | Why it matters | Headline result |
|---|---|---|---|
| 01 | [Agent Eval Harness](01-agent-eval-harness) | the trustworthy scoreboard every other project builds on: is an LLM system fit to ship? | oracle 100% validates the harness; retrieval recall@5 = 77% |
| 02 | [RAG Retrieval Lab](02-rag-retrieval-lab) | retrieval is the ceiling on every RAG answer, so measure it before blaming the model | TF-IDF and dense (LSA) tie at recall@5 = 0.75, both beat BM25 (n=300) |
| 03 | [Tool-Using Agent](03-tool-using-agent) | an observable trace turns an agent failure into a diagnosis instead of a guess | correct trace: 995 = 339,235 - 338,240 |
| 04 | [LLM Eval & Regression Suite](04-llm-eval-regression) | catches a broken capability in CI before it ships, even when overall accuracy looks fine | gate catches a hidden subtract regression (1.00 -> 0.10) |
| 05 | [Data Quality Studio](05-data-quality-studio) | corrupt or duplicated data silently poisons every metric; this catches it first | flags 9% of items; finds 18 near-duplicate pairs |
| 06 | [Healthcare Domain Transfer](06-healthcare-domain-transfer) | proves the toolkit is domain-agnostic and stays honest under class imbalance | transfers domains; exposes class-imbalance failure |

## Skills map (what an FDE or AI-engineering reviewer is looking for)

| Capability | Projects |
|---|---|
| RAG and retrieval evaluation | 01, 02, 06 |
| Agentic systems, tool use, observability | 01, 03 |
| LLM evaluation, LLM-as-judge, regression gating | 01, 04 |
| Data curation, taxonomy, labeling, human-in-the-loop | 01, 05 |
| Production engineering (tests, CI, Docker, CLI, dashboard) | 01 |
| Domain extensibility (finance and healthcare) | 01, 06 |

## Why it is built this way

- **Real data, reproducible.** FinQA (financial filings QA) and PubMedQA
  (biomedical QA) are public research datasets, both pulled from GitHub. The
  committed samples let everything run out of the box.
- **No API required.** Transparent baselines and deterministic judges mean the
  whole portfolio runs with nothing but Python packages. Every project also has a
  clean seam to plug in a real model (OpenAI, Anthropic, open weights).
- **Honest numbers.** The heuristic baselines are weak and reported as weak. The
  value is the machinery around them: the harness, the gate, the profiling, the
  trace. That is what tells you whether a real model is good enough to ship.

## Run any project

```bash
pip install scikit-learn matplotlib numpy rank_bm25
cd 02-rag-retrieval-lab && python retrieval_lab.py   # for example
```

Project 01 is a full package with tests, CI, Docker, a CLI, and a Streamlit
dashboard; see its README.

## License

MIT. Research and engineering projects; not investment or medical advice.
