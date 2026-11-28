"""The evaluation harness: run an agent over a dataset and aggregate results."""
from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean
from typing import Dict, List

from .judge import NumericJudge
from .retrieval import TfidfRetriever, retrieval_recall
from .schema import Example, ItemResult
from .taxonomy import evidence_type, failure_mode, op_type


def evaluate(examples: List[Example], agent, retriever=None, judge=None,
             k: int = 5) -> Dict:
    retriever = retriever or TfidfRetriever()
    judge = judge or NumericJudge()
    items: List[ItemResult] = []

    for ex in examples:
        retrieved = retriever.retrieve(ex, k=k)
        pred = agent.predict(ex, retrieved)
        correct = judge.score(ex, pred)
        recall = retrieval_recall(retrieved, ex.gold_evidence)
        items.append(ItemResult(
            uid=ex.uid, question=ex.question, gold_answer=ex.gold_answer,
            pred_answer=pred.answer, correct=correct,
            retrieval_recall=recall, op_type=op_type(ex),
            evidence_type=evidence_type(ex),
            failure_mode=failure_mode(ex, pred, retrieved, correct),
            rationale=pred.rationale,
        ))

    n = len(items)
    recalls = [it.retrieval_recall for it in items if it.retrieval_recall == it.retrieval_recall]
    by_op = defaultdict(list)
    by_ev = defaultdict(list)
    for it in items:
        by_op[it.op_type].append(it.correct)
        by_ev[it.evidence_type].append(it.correct)

    summary = {
        "dataset_size": n,
        "agent": getattr(agent, "name", "?"),
        "retriever": getattr(retriever, "name", "?"),
        "judge": getattr(judge, "name", "?"),
        "k": k,
        "execution_accuracy": round(mean([it.correct for it in items]), 4) if n else 0.0,
        "retrieval_recall_at_k": round(mean(recalls), 4) if recalls else None,
        "accuracy_by_op_type": {op: round(mean(v), 4) for op, v in sorted(by_op.items())},
        "accuracy_by_evidence_type": {ev: round(mean(v), 4) for ev, v in sorted(by_ev.items())},
        "failure_modes": dict(Counter(it.failure_mode for it in items)),
    }
    return {"summary": summary, "items": items}
