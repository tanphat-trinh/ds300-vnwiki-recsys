"""Project labels and exclusions onto the training catalog for evaluation."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .api import TrainData
from .data import CUTOFF, DATASET, END, VALID_END, matrix


@dataclass(frozen=True, slots=True)
class Targets:
    truth: csr_matrix
    exclude: csr_matrix
    total_pairs: int


def load_targets(data: TrainData, *, final: bool = False, directory: Path = DATASET) -> Targets:
    with np.load(directory / "history.npz") as archive:
        pairs = archive["pairs"]
    t = pairs[:, 2]
    valid = pairs[(t >= CUTOFF) & (t < VALID_END)]
    val = matrix(valid, data.users, data.items)
    if data.train.multiply(val).nnz:
        raise ValueError("Validation overlaps train")
    if not final:
        return Targets(val, data.train, len(valid))
    test = pairs[(t >= VALID_END) & (t < END)]
    truth = matrix(test, data.users, data.items)
    exclude = data.train + val
    if exclude.multiply(truth).nnz:
        raise ValueError("Test overlaps prior history")
    return Targets(truth, exclude, len(test))
