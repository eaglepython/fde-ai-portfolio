"""Tests for the harness. These run with no API and no large downloads."""
import os

import pytest

from agenteval.datasets.finqa import FinQAAdapter
from agenteval.datasets.finqa_program import execute_program, parse_number, program_head
from agenteval.agents import BaselineAgent, OracleAgent
from agenteval.curation import quality_flags, quality_score
from agenteval.evaluate import evaluate
from agenteval.judge import numeric_match
from agenteval.retrieval import TfidfRetriever, retrieval_recall

SAMPLE = os.path.join(os.path.dirname(__file__), "..", "data", "sample", "dev_sample.json")


@pytest.fixture(scope="module")
def examples():
    return FinQAAdapter().load(SAMPLE)


def test_parse_number():
    assert parse_number("$2,457") == 2457.0
    assert parse_number("(1,000)") == -1000.0
    assert parse_number("34%") == pytest.approx(0.34)
    assert parse_number("n/a") is None


def test_program_executor():
    assert execute_program("divide(637, const_5)") == pytest.approx(127.4)
    assert execute_program("subtract(10, 4), divide(#0, 4)") == pytest.approx(1.5)
    assert program_head("subtract(10, 4), divide(#0, 4)") == "multi_step"


def test_numeric_match_tolerates_scaling():
    assert numeric_match(0.34, 34.0)      # fraction vs percent
    assert numeric_match(127.4, 127.40)
    assert not numeric_match(100.0, 5.0)


def test_adapter_loads_real_examples(examples):
    assert len(examples) == 60
    ex = examples[0]
    assert ex.question
    assert ex.context and any(u.kind == "table" for u in ex.context)
    assert ex.meta["op_type"] in {
        "divide", "subtract", "add", "multiply", "multi_step",
        "table_average", "table_sum", "table_max", "table_min", "greater", "none",
    }


def test_retrieval_and_recall(examples):
    r = TfidfRetriever()
    ex = next(e for e in examples if e.gold_evidence)
    got = r.retrieve(ex, k=5)
    assert 0 <= len(got) <= 5
    rec = retrieval_recall(got, ex.gold_evidence)
    assert 0.0 <= rec <= 1.0


def test_oracle_scores_perfect(examples):
    res = evaluate(examples, OracleAgent(), k=5)
    assert res["summary"]["execution_accuracy"] == 1.0


def test_baseline_runs_and_is_bounded(examples):
    res = evaluate(examples, BaselineAgent(), k=5)
    acc = res["summary"]["execution_accuracy"]
    assert 0.0 <= acc <= 1.0
    assert set(res["summary"]["failure_modes"]) <= {
        "correct", "no_answer", "retrieval_miss", "calculation_error", "wrong_value"}


def test_curation_flags(examples):
    flagged = [e for e in examples if quality_flags(e)]
    assert isinstance(flagged, list)
    assert 0.0 <= quality_score(["short_question"]) <= 1.0


def test_llm_agent_end_to_end(examples):
    """The real-model path runs end to end.

    A deterministic mock stands in for a real LLM, which proves the full chain
    connects: prompt building, the provider call, answer parsing, and judging.
    To run an actual model, swap the mock for providers.get_provider with
    'openai', 'anthropic', or 'local' (any OpenAI-compatible server on your GPU).
    """
    from agenteval.agents import get_agent

    q2ans = {ex.question: ex.gold_answer for ex in examples}

    def mock_llm(prompt: str) -> str:
        for q, a in q2ans.items():
            if q and q in prompt and a is not None:
                return f"Based on the evidence, the answer is {a}."
        return "unknown"

    agent = get_agent("llm", provider=mock_llm)
    result = evaluate(examples, agent)
    assert "execution_accuracy" in result["summary"]
    # a correct mock model should score high: parsing and judging accept its answers
    assert result["summary"]["execution_accuracy"] > 0.8
