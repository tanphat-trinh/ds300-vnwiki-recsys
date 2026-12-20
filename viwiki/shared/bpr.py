"""S4 – shared PyTorch BPR trainer. The caller supplies the differentiable map P."""

from collections.abc import Callable

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch.nn import functional as F

from viwiki.shared.sampling import bpr_negatives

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
    z = propagate(ego)
    delta = (z[u] * (z[i] - z[j])).sum(dim=1)
    batch_size = u.shape[0]
    l2 = (
        ego[u].square().sum()
        + ego[i].square().sum()
        + ego[j].square().sum()
    )
    return F.softplus(-delta).mean() + reg * l2 / (2 * batch_size)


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
    n_users, n_items = train.shape
    rng = np.random.default_rng(seed)
    initial = rng.normal(0.0, 0.05, (n_users + n_items, dim)).astype(np.float32)
    ego = torch.tensor(initial, dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.Adam(
        [ego],
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0,
        foreach=False,
        fused=False,
    )

    rows, cols = train.nonzero()
    rows = rows.astype(np.int64, copy=False)
    cols = cols.astype(np.int64, copy=False)
    for _ in range(epochs):
        order = rng.permutation(train.nnz)
        for start in range(0, train.nnz, batch_size):
            batch = order[start : start + batch_size]
            u_np = rows[batch]
            i_np = cols[batch] + n_users
            j_np = bpr_negatives(rng, u_np, known) + n_users
            u = torch.from_numpy(u_np)
            i = torch.from_numpy(i_np)
            j = torch.from_numpy(j_np)
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(ego, propagate, u, i, j, reg)
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        z = propagate(ego)
    return np.ascontiguousarray(z.detach().cpu().numpy(), dtype=np.float32)
