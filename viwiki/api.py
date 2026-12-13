"""Training data and scoring interface shared by all recommenders."""

from dataclasses import dataclass
from typing import Protocol, Self

import numpy as np
from scipy.sparse import csr_matrix

Article = tuple[int, str, str, str]  # page_id, title, lead, URL
Config = dict[str, int | float]


@dataclass(frozen=True, slots=True)
class TrainData:
    users: np.ndarray
    items: np.ndarray
    train: csr_matrix
    last: csr_matrix
    docs: tuple[Article, ...]


class Recommender(Protocol):
    def fit(self, data: TrainData, config: Config) -> Self:
        """Fit on train only. Return the fitted instance."""
        ...

    def score(self, user_indices: np.ndarray) -> np.ndarray:
        """Finite real scores [batch, items], before any exclusion."""
        ...
