"""S4 – shared PyTorch BPR trainer. The caller supplies the differentiable map P."""

from collections.abc import Callable

import numpy as np
import torch
from scipy.sparse import csr_matrix

Propagate = Callable[[torch.Tensor], torch.Tensor]


def batch_loss(
    ego: torch.Tensor,
    propagate: Propagate,
    u: torch.Tensor,
    i: torch.Tensor,
    j: torch.Tensor,
    reg: float,
) -> torch.Tensor:
    """i and j include +U. Return a scalar loss connected to ego by autograd."""
    raise NotImplementedError("S4: batch_loss")


def train_bpr(
    train: csr_matrix,
    known: csr_matrix,
    propagate: Propagate,
    *,
    dim: int,
    epochs: int,
    batch_size: int,
    lr: float,
    reg: float,
    seed: int,
) -> np.ndarray:
    """Use one NumPy RNG and PyTorch autograd/Adam. Return final Z as float32 NumPy [U+I, dim]."""
    raise NotImplementedError("S4: train_bpr")
