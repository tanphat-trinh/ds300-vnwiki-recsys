"""M3: matrix factorization with the identity map in the BPR trainer."""

from typing import Self

import numpy as np

from ..api import Config, TrainData
from ..shared.bpr import train_bpr


class BPRMF:
    emb: np.ndarray  # Final Z saved in weights.npy
    _n_users: int

    def fit(self, data: TrainData, config: Config) -> Self:
        self.emb = train_bpr(
            data.train,
            data.known,
            lambda ego: ego,
            dim=config["dim"],
            epochs=config["epochs"],
            batch_size=config["batch_size"],
            lr=config["lr"],
            reg=config["reg"],
            seed=config["seed"],
        )
        self._n_users = data.train.shape[0]
        return self

    def score(self, user_indices: np.ndarray) -> np.ndarray:
        return self.emb[user_indices] @ self.emb[self._n_users :].T
