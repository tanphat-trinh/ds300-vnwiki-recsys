"""M2: aggregate historical-to-candidate neighbors using CSR edge weights."""

from typing import Self

import numpy as np

from ..api import Config, TrainData


class ContentKNN:
    def fit(self, data: TrainData, config: Config) -> Self:
        raise NotImplementedError("M2: ContentKNN.fit")

    def score(self, user_indices: np.ndarray) -> np.ndarray:
        raise NotImplementedError("M2: ContentKNN.score")
