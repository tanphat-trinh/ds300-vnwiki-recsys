"""See M4 in TASKS.md."""

from typing import Self

import numpy as np

from ..api import Config, TrainData


class LinearSVM:
    def fit(self, data: TrainData, config: Config) -> Self:
        raise NotImplementedError("M4: LinearSVM.fit")

    def score(self, user_indices: np.ndarray) -> np.ndarray:
        raise NotImplementedError("M4: LinearSVM.score")
