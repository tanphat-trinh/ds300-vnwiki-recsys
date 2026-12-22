"""M4: historical positives, candidate negatives and candidate scoring."""

from typing import Self

import numpy as np
from scipy.sparse import csr_matrix, vstack
from sklearn.svm import LinearSVC

from ..api import Config, TrainData
from ..shared import sampling, text


class LinearSVM:
    _train: csr_matrix
    _known: csr_matrix
    _candidates: csr_matrix
    _historical: csr_matrix
    _c: float
    _neg_ratio: int
    _seed: int

    def fit(self, data: TrainData, config: Config) -> Self:
        candidates, historical = text.tfidf(data)
        self._train = data.train
        self._known = data.known
        self._candidates = candidates
        self._historical = historical
        self._c = float(config["C"])
        self._neg_ratio = int(config["neg_ratio"])
        self._seed = int(config["seed"])
        return self

    def score(self, user_indices: np.ndarray) -> np.ndarray:
        users = np.asarray(user_indices, dtype=np.int64)
        n_items = self._candidates.shape[0]
        scores = np.empty((len(users), n_items), dtype=np.float32)
        for row, user in enumerate(users):
            u = int(user)
            lo = int(self._train.indptr[u])
            hi = int(self._train.indptr[u + 1])
            n_pos = hi - lo
            if n_pos == 0:
                raise ValueError(f"Editor {u} has no positive training samples")
            neg = sampling.svm_negatives(
                self._train,
                self._known,
                u,
                neg_ratio=self._neg_ratio,
                seed=self._seed,
            )
            features = vstack(
                (self._historical[lo:hi], self._candidates[neg]),
                format="csr",
            )
            labels = np.empty(n_pos + len(neg), dtype=np.int8)
            labels[:n_pos] = 1
            labels[n_pos:] = 0
            clf = LinearSVC(
                C=self._c,
                penalty="l2",
                loss="squared_hinge",
                dual=True,
                fit_intercept=True,
                intercept_scaling=1,
                class_weight="balanced",
                random_state=self._seed,
                tol=1e-3,
                max_iter=1500,
            )
            clf.fit(features, labels)
            scores[row] = self._candidates @ clf.coef_[0].astype(np.float32)
        return scores
