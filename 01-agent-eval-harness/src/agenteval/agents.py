"""Agents that answer a question from retrieved evidence.

Three are provided:

* ``OracleAgent`` returns the gold answer. It is not a real solver; it exists to
  validate the judge and to give an upper bound on the harness.
* ``BaselineAgent`` is a transparent, no-API heuristic: it reads the operation
  from the question, pulls candidate numbers from the retrieved evidence, and
  computes. It is a reference point, honestly reported, not a strong model.
* ``LLMAgent`` calls a real model provider (OpenAI, Anthropic, or any callable).
  It is optional and only runs when you supply a provider, so the harness works
  with no API access at all.
"""
from __future__ import annotations

import re
from typing import Callable, List, Optional

from .datasets.finqa_program import parse_number
from .schema import ContextUnit, Example, Prediction


def _numbers_in(units: List[ContextUnit]) -> List[float]:
    nums: List[float] = []
    for u in units:
        for tok in re.findall(r"\(?-?\$?\d[\d,]*\.?\d*\)?%?", u.text):
            v = parse_number(tok)
            if v is not None:
                nums.append(v)
    return nums


class OracleAgent:
    name = "oracle"

    def predict(self, ex: Example, retrieved: List[ContextUnit]) -> Prediction:
        return Prediction(answer=ex.gold_answer, answer_text=ex.gold_answer_text,
                          rationale="gold answer (upper bound)",
                          used_uids=[u for u in ex.gold_evidence])


class BaselineAgent:
    """Heuristic numeric reasoner over retrieved evidence. No API required."""
    name = "baseline"

    def predict(self, ex: Example, retrieved: List[ContextUnit]) -> Prediction:
        q = ex.question.lower()
        nums = _numbers_in(retrieved)
        used = [u.uid for u in retrieved]
        if not nums:
            return Prediction(answer=None, rationale="no numbers retrieved", used_uids=used)

        # pick operation from question wording
        if any(w in q for w in ("average", "mean", "per ")):
            op = "divide_count"
        elif any(w in q for w in ("difference", "change", "increase", "decrease", "growth",
                                   "more than", "less than", "net")):
            op = "subtract"
        elif any(w in q for w in ("percent", "ratio", "proportion", "portion", "%", "rate")):
            op = "ratio"
        elif any(w in q for w in ("total", "sum", "combined")):
            op = "sum"
        elif any(w in q for w in ("times", "product", "multipl")):
            op = "multiply"
        else:
            op = "subtract"

        top = nums[:2] if len(nums) >= 2 else nums
        try:
            if op == "sum":
                ans = float(sum(nums[:4]))
            elif op == "divide_count":
                ans = top[0] / max(len(nums), 1)
            elif op == "ratio":
                ans = (top[0] / top[1]) if len(top) == 2 and top[1] != 0 else top[0]
            elif op == "multiply":
                ans = top[0] * top[1] if len(top) == 2 else top[0]
            else:  # subtract
                ans = (top[0] - top[1]) if len(top) == 2 else top[0]
        except (ZeroDivisionError, IndexError):
            ans = None
        return Prediction(answer=ans, answer_text=str(ans),
                          rationale=f"heuristic op={op} on {top}", used_uids=used)


class LLMAgent:
    """Answers with a real model. ``provider`` is any callable prompt -> text.

    Adapters for OpenAI / Anthropic live in ``providers.py`` and are imported
    lazily, so importing this module never requires those SDKs or a key.
    """
    name = "llm"

    def __init__(self, provider: Callable[[str], str]):
        self.provider = provider

    def _prompt(self, ex: Example, retrieved: List[ContextUnit]) -> str:
        evidence = "\n".join(f"- [{u.uid}] {u.text}" for u in retrieved)
        return (
            "You are a careful financial analyst. Use only the evidence below.\n"
            "Answer with a single number (no units, no commas). If the evidence is\n"
            "insufficient, answer 'unknown'.\n\n"
            f"Evidence:\n{evidence}\n\nQuestion: {ex.question}\nAnswer:"
        )

    def predict(self, ex: Example, retrieved: List[ContextUnit]) -> Prediction:
        text = self.provider(self._prompt(ex, retrieved))
        ans = parse_number((re.findall(r"-?\$?\d[\d,]*\.?\d*%?", text) or [""])[0])
        return Prediction(answer=ans, answer_text=text.strip(),
                          rationale="llm", used_uids=[u.uid for u in retrieved])


def get_agent(name: str, provider: Optional[Callable[[str], str]] = None):
    if name == "oracle":
        return OracleAgent()
    if name == "baseline":
        return BaselineAgent()
    if name == "llm":
        if provider is None:
            raise ValueError("llm agent needs a provider; see providers.py")
        return LLMAgent(provider)
    raise ValueError(f"unknown agent: {name}")
