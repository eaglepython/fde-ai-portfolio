"""Judging a prediction against the gold answer.

The default judge is deterministic numeric matching (the standard FinQA
"execution accuracy" idea): a prediction is correct if it is numerically close to
the gold answer. It tolerates the common percent-vs-fraction scaling (0.34 vs 34)
because datasets are inconsistent about it. An optional LLM-as-judge rubric is
provided for grading reasoning quality, and only runs when a provider is given.
"""
from __future__ import annotations

from typing import Callable, Optional

from .schema import Example, Prediction


def numeric_match(pred: Optional[float], gold: Optional[float],
                  rel_tol: float = 1e-3, abs_tol: float = 1e-2) -> bool:
    if pred is None or gold is None:
        return False
    for p in (pred, pred * 100.0, pred / 100.0):  # tolerate percent/fraction scaling
        if abs(p - gold) <= abs_tol:
            return True
        denom = max(abs(gold), 1e-9)
        if abs(p - gold) / denom <= rel_tol:
            return True
    return False


class NumericJudge:
    name = "numeric"

    def score(self, ex: Example, pred: Prediction) -> bool:
        return numeric_match(pred.answer, ex.gold_answer)


RUBRIC = """You are grading a financial QA answer. Score 1-5 for:
- grounding (is the answer supported by the cited evidence?)
- correctness (does it match the expected answer?)
- reasoning (is the arithmetic/logic sound?)
Return JSON: {"grounding": n, "correctness": n, "reasoning": n, "note": "..."}."""


class LLMJudge:
    """Optional reasoning-quality judge. ``provider`` is a prompt -> text callable."""
    name = "llm_judge"

    def __init__(self, provider: Callable[[str], str]):
        self.provider = provider

    def score_text(self, ex: Example, pred: Prediction) -> str:
        prompt = (f"{RUBRIC}\n\nQuestion: {ex.question}\n"
                  f"Expected answer: {ex.gold_answer_text}\n"
                  f"Model answer: {pred.answer_text}\n"
                  f"Model rationale: {pred.rationale}\n")
        return self.provider(prompt)
