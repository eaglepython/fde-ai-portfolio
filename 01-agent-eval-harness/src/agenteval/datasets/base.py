"""Dataset adapter protocol.

To add a new domain, implement ``load(path) -> list[Example]``. The rest of the
harness (retrieval, agents, judge, evaluation, curation, reporting) works
unchanged, which is what makes this a general-purpose framework rather than a
one-dataset script.
"""
from __future__ import annotations

from typing import List, Protocol

from ..schema import Example


class DatasetAdapter(Protocol):
    name: str

    def load(self, path: str, limit: int | None = None) -> List[Example]:
        ...
