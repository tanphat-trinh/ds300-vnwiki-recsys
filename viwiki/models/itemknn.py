"""M1: article neighbors from shared editors."""

from typing import Self

import numpy as np

from ..api import Config, TrainData


class ItemKNN:
    def fit(self, data: TrainData, config: Config) -> Self:
        raise NotImplementedError("M1: ItemKNN.fit")

    def score(self, user_indices: np.ndarray) -> np.ndarray:
        raise NotImplementedError("M1: ItemKNN.score")
