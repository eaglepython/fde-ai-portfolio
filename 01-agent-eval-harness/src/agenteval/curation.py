"""Data-quality curation: find weak items and export them for human review.

Training and evaluation data is only as good as its weakest items. These checks
flag the problems that actually show up in numerical QA data, score each item,
and export the flagged ones in a schema you can load straight into Argilla
(https://argilla.io) for human-in-the-loop labeling.
"""
from __future__ import annotations

import json
from typing import Dict, List

from .datasets.finqa_program import parse_number
from .judge import numeric_match
from .schema import Example


def quality_flags(ex: Example) -> List[str]:
    flags: List[str] = []
    if not ex.gold_evidence:
        flags.append("missing_evidence")
    if ex.gold_answer is None:
        flags.append("non_numeric_answer")
    if len(ex.question.split()) < 4:
        flags.append("short_question")
    # cross-check: does the annotated program execute to the gold answer?
    prog_exec = ex.meta.get("program_exec")
    if prog_exec is not None and ex.gold_answer is not None:
        if not numeric_match(prog_exec, ex.gold_answer):
            flags.append("program_answer_mismatch")
    elif ex.meta.get("program") and prog_exec is None:
        flags.append("program_not_executable")
    # answer text vs executed answer sanity
    at = parse_number(ex.gold_answer_text)
    if at is not None and ex.gold_answer is not None and not numeric_match(at, ex.gold_answer):
        flags.append("answer_text_mismatch")
    return flags


def quality_score(flags: List[str]) -> float:
    """1.0 is clean; each flag subtracts weight."""
    weights = {
        "missing_evidence": 0.4, "program_answer_mismatch": 0.4,
        "non_numeric_answer": 0.3, "program_not_executable": 0.2,
        "answer_text_mismatch": 0.2, "short_question": 0.1,
    }
    return round(max(0.0, 1.0 - sum(weights.get(f, 0.1) for f in flags)), 3)


def curate(examples: List[Example]) -> Dict:
    records = []
    for ex in examples:
        flags = quality_flags(ex)
        records.append({"uid": ex.uid, "flags": flags, "score": quality_score(flags)})
    flagged = [r for r in records if r["flags"]]
    return {
        "n": len(records),
        "n_flagged": len(flagged),
        "flag_counts": _counts(records),
        "mean_quality": round(sum(r["score"] for r in records) / max(len(records), 1), 3),
        "records": records,
    }


def _counts(records) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in records:
        for f in r["flags"]:
            out[f] = out.get(f, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def export_argilla(examples: List[Example], path: str, only_flagged: bool = True) -> int:
    """Write an Argilla-compatible JSONL dataset for human review. Returns count."""
    written = 0
    with open(path, "w", encoding="utf-8") as fh:
        for ex in examples:
            flags = quality_flags(ex)
            if only_flagged and not flags:
                continue
            context = "\n".join(u.text for u in ex.context if u.uid in set(ex.gold_evidence)) \
                or "\n".join(u.text for u in ex.context[:8])
            record = {
                "fields": {
                    "question": ex.question,
                    "context": context,
                    "proposed_answer": ex.gold_answer_text,
                },
                "metadata": {
                    "uid": ex.uid,
                    "op_type": ex.meta.get("op_type", ""),
                    "quality_flags": flags,
                    "quality_score": quality_score(flags),
                },
                # suggested questions for the human reviewer
                "suggestions": {
                    "answer_is_correct": None,
                    "evidence_is_sufficient": None,
                    "notes": "",
                },
            }
            fh.write(json.dumps(record) + "\n")
            written += 1
    return written
