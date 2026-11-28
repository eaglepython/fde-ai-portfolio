"""Parser and executor for FinQA reasoning programs.

FinQA annotates each question with a small DSL program, for example
``divide(637, const_5)`` or multi-step ``subtract(206588, 181001), divide(#0, 181001)``.
Executing these programs lets us (a) validate the gold answers, (b) power an
oracle agent, and (c) check dataset quality. The executor is deliberately small
and dependency-free.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

CONSTS = {
    "const_1": 1.0, "const_2": 2.0, "const_3": 3.0, "const_4": 4.0,
    "const_5": 5.0, "const_6": 6.0, "const_7": 7.0, "const_8": 8.0,
    "const_9": 9.0, "const_10": 10.0, "const_100": 100.0,
    "const_1000": 1000.0, "const_10000": 10000.0, "const_1000000": 1_000_000.0,
    "const_m1": -1.0, "const_1000000000": 1_000_000_000.0,
}

ARITH = {"add", "subtract", "multiply", "divide", "exp", "greater"}
TABLE_OPS = {"table_sum", "table_average", "table_max", "table_min", "table_count"}


def parse_number(token: str) -> Optional[float]:
    """Parse a FinQA number token (handles $, commas, %, parentheses-negatives)."""
    if token is None:
        return None
    t = str(token).strip().lower().replace("$", "").replace(",", "").replace(" ", "")
    if t in ("", "n/a", "-", "--"):
        return None
    neg = False
    if t.startswith("(") and t.endswith(")"):
        neg, t = True, t[1:-1]
    pct = t.endswith("%")
    if pct:
        t = t[:-1]
    try:
        val = float(t)
    except ValueError:
        return None
    if pct:
        val /= 100.0
    return -val if neg else val


def parse_program(program: str) -> List[Tuple[str, List[str]]]:
    """Parse a program string into an ordered list of (op, raw_args)."""
    if not program or program.strip().lower() in ("none", ""):
        return []
    steps: List[Tuple[str, List[str]]] = []
    # split top-level operations: "op(a, b), op2(#0, c)"
    for m in re.finditer(r"([a-z_]+)\(([^()]*)\)", program.strip()):
        op = m.group(1)
        args = [a.strip() for a in m.group(2).split(",") if a.strip() != ""]
        steps.append((op, args))
    return steps


def _resolve(arg: str, results: List[float], table: Optional[List[List[str]]]) -> Optional[float]:
    if arg.startswith("#"):
        idx = int(arg[1:])
        return results[idx] if 0 <= idx < len(results) else None
    if arg in CONSTS:
        return CONSTS[arg]
    return parse_number(arg)


def _table_column_values(table: List[List[str]], arg: str) -> List[float]:
    """Best-effort extraction of numeric values for a table op argument."""
    vals: List[float] = []
    if not table:
        return vals
    want = arg.strip().lower()
    for row in table[1:]:
        label = row[0].strip().lower() if row else ""
        if want and (want in label or label in want):
            for cell in row[1:]:
                v = parse_number(cell)
                if v is not None:
                    vals.append(v)
            return vals
    # fall back: all numeric cells
    for row in table[1:]:
        for cell in row[1:]:
            v = parse_number(cell)
            if v is not None:
                vals.append(v)
    return vals


def execute_program(program: str, table: Optional[List[List[str]]] = None) -> Optional[float]:
    """Execute a FinQA program and return the numeric result, or None if it cannot run."""
    steps = parse_program(program)
    if not steps:
        return None
    results: List[float] = []
    for op, args in steps:
        try:
            if op in ARITH:
                a = _resolve(args[0], results, table)
                b = _resolve(args[1], results, table)
                if a is None or b is None:
                    return None
                if op == "add":
                    r = a + b
                elif op == "subtract":
                    r = a - b
                elif op == "multiply":
                    r = a * b
                elif op == "divide":
                    r = a / b if b != 0 else None
                elif op == "exp":
                    r = a ** b
                elif op == "greater":
                    r = 1.0 if a > b else 0.0
                else:
                    r = None
            elif op in TABLE_OPS and table is not None:
                vals = _table_column_values(table, args[0] if args else "")
                if not vals:
                    return None
                if op == "table_sum":
                    r = sum(vals)
                elif op == "table_average":
                    r = sum(vals) / len(vals)
                elif op == "table_max":
                    r = max(vals)
                elif op == "table_min":
                    r = min(vals)
                elif op == "table_count":
                    r = float(len(vals))
                else:
                    r = None
            else:
                return None
            if r is None:
                return None
            results.append(r)
        except (IndexError, ZeroDivisionError, ValueError, TypeError):
            return None
    return results[-1] if results else None


def program_head(program: str) -> str:
    steps = parse_program(program)
    if not steps:
        return "none"
    if len(steps) > 1:
        return "multi_step"
    return steps[0][0]
