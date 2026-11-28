"""Question taxonomy and failure-mode classification.

Breaking results down by question type and by how an answer failed is what turns
a single accuracy number into something you can act on. Op and evidence types
come from adapter-provided hints when available, with generic fallbacks, so this
works for any dataset.
"""
from __future__ import annotations

from typing import List, Optional

from .retrieval import retrieval_recall
from .schema import ContextUnit, Example, Prediction


def op_type(ex: Example) -> str:
    return ex.meta.get("op_type") or "unknown"


def evidence_type(ex: Example) -> str:
    if ex.meta.get("evidence_type"):
        return ex.meta["evidence_type"]
    kinds = {u.kind for u in ex.context if u.uid in set(ex.gold_evidence)}
    if {"table", "text"} <= kinds:
        return "hybrid"
    if "table" in kinds:
        return "table"
    if "text" in kinds:
        return "text"
    return "unknown"


def failure_mode(ex: Example, pred: Prediction, retrieved: List[ContextUnit],
                 correct: bool) -> str:
    """Why did this item fail (or succeed)?"""
    if correct:
        return "correct"
    if pred.answer is None:
        return "no_answer"
    recall = retrieval_recall(retrieved, ex.gold_evidence)
    if recall == recall and recall < 0.5:  # recall is not NaN and low
        return "retrieval_miss"
    # evidence was retrieved but the answer is wrong: did we at least get the
    # right order of magnitude? If yes it reads as a calculation slip; if not,
    # the wrong values were used.
    if ex.gold_answer not in (None, 0):
        ratio = abs(pred.answer) / max(abs(ex.gold_answer), 1e-9)
        if 0.1 <= ratio <= 10:
            return "calculation_error"
    return "wrong_value"
