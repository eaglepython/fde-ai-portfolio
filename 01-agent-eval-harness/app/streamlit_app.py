"""Streamlit dashboard for the evaluation harness.

    PYTHONPATH=src streamlit run app/streamlit_app.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
import streamlit as st

from agenteval.agents import get_agent
from agenteval.curation import curate
from agenteval.datasets.finqa import FinQAAdapter
from agenteval.evaluate import evaluate

st.set_page_config(page_title="Agent Eval Harness", layout="wide")
DATA = os.path.join(os.path.dirname(__file__), "..", "data", "sample", "dev_sample.json")


@st.cache_data
def load(path):
    return FinQAAdapter().load(path)


st.title("LLM Agent Evaluation and Data-Curation Harness")
st.caption("Retrieval-augmented agents on financial QA (FinQA). Domain-agnostic core; "
           "runs with no API using a transparent baseline, or plug in a real model.")

examples = load(DATA)
col = st.sidebar
col.header("Run")
agent_name = col.selectbox("Agent", ["baseline", "oracle"],
                           help="oracle returns the gold answer and validates the harness")
k = col.slider("Retrieval k", 1, 10, 5)
n = col.slider("Items", 10, len(examples), min(60, len(examples)))

res = evaluate(examples[:n], get_agent(agent_name), k=k)
s = res["summary"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Execution accuracy", f"{s['execution_accuracy']:.0%}")
m2.metric(f"Retrieval recall@{k}",
          f"{s['retrieval_recall_at_k']:.0%}" if s['retrieval_recall_at_k'] is not None else "n/a")
m3.metric("Items", s["dataset_size"])
m4.metric("Agent", s["agent"])

c1, c2 = st.columns(2)
with c1:
    st.subheader("Accuracy by question type")
    st.bar_chart(pd.Series(s["accuracy_by_op_type"], name="accuracy"))
with c2:
    st.subheader("Failure modes")
    st.bar_chart(pd.Series(s["failure_modes"], name="count"))

st.subheader("Per-item results")
df = pd.DataFrame([vars(it) for it in res["items"]])
st.dataframe(df[["question", "op_type", "evidence_type", "gold_answer",
                 "pred_answer", "correct", "retrieval_recall", "failure_mode"]],
             use_container_width=True, height=320)

st.subheader("Data-quality curation")
cur = curate(examples[:n])
q1, q2, q3 = st.columns(3)
q1.metric("Flagged items", cur["n_flagged"])
q2.metric("Mean quality", cur["mean_quality"])
q3.metric("Checks", len(cur["flag_counts"]))
st.write("Flag counts:", cur["flag_counts"])
st.caption("Flagged items export to an Argilla-compatible JSONL for human review "
           "(see `agenteval.cli curate`).")
