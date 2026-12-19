"""Training data and scoring interface shared by all recommenders."""

from dataclasses import dataclass
from typing import NamedTuple, Protocol, Self

import numpy as np
from scipy.sparse import csr_matrix


class Article(NamedTuple):
    page_id: int
    revision_id: int
    timestamp: int
    title: str
    lead: str

    @property
    def url(self) -> str:
        return f"https://vi.wikipedia.org/w/index.php?oldid={self.revision_id}"


Config = dict[str, int | float]


@dataclass(frozen=True, slots=True)
class TrainData:
    users: np.ndarray
    items: np.ndarray
    train: csr_matrix
    last: csr_matrix
    known: csr_matrix
    historical: tuple[Article, ...]
    candidates: tuple[Article, ...]


class Recommender(Protocol):
    def fit(self, data: TrainData, config: Config) -> Self:
        """Fit on train only. Return the fitted instance."""
        ...

    def score(self, user_indices: np.ndarray) -> np.ndarray:
        """Finite real scores [batch, items], before any exclusion."""
        ...
