"""Retrieval over an example's context units.

A RAG system is only as good as what it retrieves, so retrieval is measured
separately from answering. The default retriever is TF-IDF (fast, dependency
light, no API or model download required); swap in embeddings by implementing
the same ``retrieve`` signature.
"""
from __future__ import annotations

from typing import List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .schema import ContextUnit, Example


class TfidfRetriever:
    name = "tfidf"

    def retrieve(self, ex: Example, k: int = 5) -> List[ContextUnit]:
        units = [u for u in ex.context if u.text.strip()]
        if not units:
            return []
        corpus = [u.text for u in units]
        vec = TfidfVectorizer(stop_words="english")
        try:
            matrix = vec.fit_transform(corpus + [ex.question])
        except ValueError:
            return units[:k]
        sims = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
        order = sims.argsort()[::-1][:k]
        return [units[i] for i in order]


def retrieval_recall(retrieved: List[ContextUnit], gold_evidence: List[str]) -> float:
    """Fraction of gold evidence units present in the retrieved set."""
    if not gold_evidence:
        return float("nan")  # undefined when no gold evidence is annotated
    got = {u.uid for u in retrieved}
    hit = sum(1 for g in gold_evidence if g in got)
    return hit / len(gold_evidence)
