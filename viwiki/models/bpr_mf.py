"""See M3 in TASKS.md."""

from typing import Self

import numpy as np

from ..api import Config, TrainData


class BPRMF:
    emb: np.ndarray  # final Z, for evidence export

    def fit(self, data: TrainData, config: Config) -> Self:
        raise NotImplementedError("M3: BPRMF.fit")

    def score(self, user_indices: np.ndarray) -> np.ndarray:
        raise NotImplementedError("M3: BPRMF.score")
