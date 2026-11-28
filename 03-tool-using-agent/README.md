# 03 - Tool-Using Agent with an Observable Trace

**A production agent is a loop, not a prompt, and when it fails in the wild you get a
log, not a debugger.**

## Problem

A real agent thinks, calls a tool, reads the result, and repeats. When that loop fails
in production you cannot attach a debugger, you only have whatever it logged, and most
agent demos log nothing.

## Goal

Make every step of the loop auditable, so a wrong answer can be traced to the exact step
that broke instead of guessed at.

## Approach

Build the loop explicitly over real FinQA questions with two tools, a `retrieve` tool
for evidence and a `calc` tool the agent must call to do arithmetic (it cannot just
assert a number), and log every thought, tool call, argument, and observation. The
planner is a transparent rule-based policy so it runs with no API; the architecture
(tool registry, trace, step loop) is what you keep when you swap the policy for an LLM,
where only `plan_op()` changes.

## Impact

The trace turns an agent failure into a fast diagnosis: it shows exactly where a run
goes wrong (usually number selection, not the arithmetic), which is the information you
need to fix it. Observability like this is what keeps an agent maintainable over time,
not just impressive in a demo.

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
