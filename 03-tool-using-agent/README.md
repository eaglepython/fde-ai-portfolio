# 03 - Tool-Using Agent with an Observable Trace

A production agent is a loop, not a prompt: it thinks, calls a tool, reads the
result, and repeats. This project builds that loop explicitly over real FinQA
questions, with two tools and a full trace of every step.

- **Tools:** a `retrieve` tool (find relevant evidence) and a `calc` tool (the
  agent must call it to do arithmetic, it cannot just assert a number).
- **Trace:** every thought, tool call, arguments, and observation is logged, so
  the run is auditable, exactly what you need to debug an agent in production.
- **Analysis:** accuracy by reasoning depth (1-step vs multi-step) and how tool
  calls are spent across the run.

The planner is a transparent rule-based policy, so this runs with no API. The
architecture (tool registry, trace, step loop) is what you keep when you swap the
policy for an LLM; only `plan_op()` changes.

## A real trace

The agent correctly answers "what was the increase in class A common stock
issued and outstanding between years" by retrieving the table, extracting the two
year values, and calling the calculator to subtract them:

| step | tool | args | observation |
|---|---|---|---|
| 1. find relevant evidence | `retrieve` | q, k=5 | table_2, text_16, table_6, ... |
| 2. extract candidate numbers | `parse` | from retrieved | 339235, 338240, -4, 0.4, ... |
| 3. apply subtract | `calc` | subtract(339235, 338240) | **995.0** (gold: 995.0) |

## Results (n = 298)

![analysis](figures/agent_analysis.png)

Overall accuracy of the rule-based policy is about **4%**, reported straight. The
honest reading: picking the right two numbers out of everything retrieved is the
hard part, and a keyword policy mostly cannot. That is the point of the project.
The trace shows you *exactly* where it goes wrong (usually number selection, not
the arithmetic), which is the information you need to improve it, and the place an
LLM policy earns its keep.

## Run it

```bash
pip install matplotlib
python tool_agent.py
```

## Why it matters for production

Observability is what separates a demo agent from one you can operate. The trace
here is the same pattern you would ship: structured steps you can log, replay, and
evaluate. Swap the rule-based planner for an LLM and the harness, trace, and
analysis all carry over unchanged.
