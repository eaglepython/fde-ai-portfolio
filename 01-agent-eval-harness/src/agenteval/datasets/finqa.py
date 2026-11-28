"""FinQA dataset adapter.

FinQA (Chen et al., 2021) is question answering over real financial filings that
requires numerical reasoning across report text and a table. Each item carries a
gold numeric answer, a reasoning program, and gold evidence, which lets us
compute real, checkable metrics. This adapter maps FinQA into the harness's
domain-agnostic ``Example`` schema.

Dataset: https://github.com/czyssrs/FinQA  (MIT-licensed research dataset)
"""
from __future__ import annotations

import json
from typing import List, Optional

from ..schema import ContextUnit, Example
from .finqa_program import execute_program, program_head


def _render_table_row(table: List[List[str]], r: int) -> str:
    if r == 0 or r >= len(table):
        return " | ".join(table[r]) if 0 <= r < len(table) else ""
    header = table[0]
    row = table[r]
    label = row[0]
    parts = []
    for c in range(1, len(row)):
        col = header[c] if c < len(header) else f"col{c}"
        parts.append(f"{col} is {row[c]}")
    return f"{label}: " + " ; ".join(parts)


def _context_units(ex: dict) -> List[ContextUnit]:
    units: List[ContextUnit] = []
    pre = ex.get("pre_text", []) or []
    post = ex.get("post_text", []) or []
    table = ex.get("table", []) or []
    for i, t in enumerate(pre):
        units.append(ContextUnit(uid=f"text_{i}", text=t.strip(), kind="text"))
    for j, t in enumerate(post):
        units.append(ContextUnit(uid=f"text_{len(pre)+j}", text=t.strip(), kind="text"))
    for r in range(len(table)):
        units.append(ContextUnit(uid=f"table_{r}", text=_render_table_row(table, r), kind="table"))
    return units


def _evidence_type(gold_evidence: List[str]) -> str:
    has_tbl = any(u.startswith("table_") for u in gold_evidence)
    has_txt = any(u.startswith("text_") for u in gold_evidence)
    if has_tbl and has_txt:
        return "hybrid"
    if has_tbl:
        return "table"
    if has_txt:
        return "text"
    return "unknown"


class FinQAAdapter:
    name = "finqa"

    def load(self, path: str, limit: Optional[int] = None) -> List[Example]:
        raw = json.load(open(path, encoding="utf-8"))
        if limit:
            raw = raw[:limit]
        out: List[Example] = []
        for ex in raw:
            qa = ex.get("qa", {})
            program = qa.get("program", "") or ""
            gold_ev = list((qa.get("gold_inds") or {}).keys())
            table = ex.get("table", []) or []
            exe = qa.get("exe_ans")
            gold_answer = float(exe) if isinstance(exe, (int, float)) else None
            n_steps = len([s for s in program.split("),") if s.strip()])
            out.append(Example(
                uid=ex.get("id", ""),
                question=qa.get("question", "").strip(),
                context=_context_units(ex),
                gold_answer=gold_answer,
                gold_answer_text=str(qa.get("answer", "")).strip(),
                gold_evidence=gold_ev,
                meta={
                    "program": program,
                    "op_type": program_head(program),
                    "evidence_type": _evidence_type(gold_ev),
                    "hops": n_steps,
                    "table": table,
                    "filename": ex.get("filename", ""),
                    # executed gold program, for curation cross-checks
                    "program_exec": execute_program(program, table),
                },
            ))
        return out
