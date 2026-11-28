"""Domain-agnostic data model for the evaluation harness.

The harness core (retrieval, agents, judging, evaluation, curation, reporting)
only depends on these types. A dataset adapter maps a specific dataset (FinQA,
and anything you add later) into ``Example`` objects, which keeps the whole
pipeline reusable across domains.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ContextUnit:
    """A single retrievable piece of evidence (a sentence, a table row, ...)."""
    uid: str
    text: str
    kind: str = "text"  # "text" | "table" | other domain kinds


@dataclass
class Example:
    """One question grounded in a set of context units, with a gold answer."""
    uid: str
    question: str
    context: List[ContextUnit]
    gold_answer: Optional[float] = None        # numeric gold answer when applicable
    gold_answer_text: str = ""
    gold_evidence: List[str] = field(default_factory=list)  # uids of gold context
    meta: Dict = field(default_factory=dict)   # adapter-specific hints (program, op, ...)


@dataclass
class Prediction:
    answer: Optional[float] = None
    answer_text: str = ""
    rationale: str = ""
    used_uids: List[str] = field(default_factory=list)


@dataclass
class ItemResult:
    uid: str
    question: str
    gold_answer: Optional[float]
    pred_answer: Optional[float]
    correct: bool
    retrieval_recall: float
    op_type: str
    evidence_type: str
    failure_mode: str
    rationale: str = ""
