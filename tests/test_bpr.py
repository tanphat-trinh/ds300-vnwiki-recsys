"""Tests for the shared PyTorch BPR loss and trainer."""

import numpy as np
import torch

from viwiki.shared.bpr import batch_loss


def test_batch_loss_identity_matches_hand_loss_and_gradient():
    ego_np = np.array(
        [
            [0.5, -1.0],
            [-0.25, 0.75],
            [0.8, 0.4],
            [-0.6, 0.3],
            [0.2, -0.9],
        ],
        dtype=np.float32,
    )
    ego_np_ref = ego_np.copy()
    u = np.array([0, 0, 1])
    i = np.array([2, 3, 3])
    j = np.array([4, 2, 4])
    reg = 0.1

    delta = np.sum(ego_np_ref[u] * (ego_np_ref[i] - ego_np_ref[j]), axis=1)
    expected_loss = np.mean(np.logaddexp(0.0, -delta)) + reg * (
        np.sum(ego_np_ref[u] ** 2)
        + np.sum(ego_np_ref[i] ** 2)
        + np.sum(ego_np_ref[j] ** 2)
    ) / (2 * len(u))

    expected_grad = np.zeros_like(ego_np_ref)
    s = -1.0 / (1.0 + np.exp(delta)) / len(u)
    for k in range(len(u)):
        expected_grad[i[k]] += s[k] * ego_np_ref[u[k]]
        expected_grad[j[k]] -= s[k] * ego_np_ref[u[k]]
        expected_grad[u[k]] += s[k] * (ego_np_ref[i[k]] - ego_np_ref[j[k]])
    counts = np.zeros(ego_np_ref.shape[0])
    for rows in (u, i, j):
        for row in rows:
            counts[row] += 1
    expected_grad += reg * counts[:, None] * ego_np_ref / len(u)

    ego = torch.tensor(ego_np, dtype=torch.float32, requires_grad=True)
    loss = batch_loss(
        ego,
        lambda e: e,
        torch.tensor(u),
        torch.tensor(i),
        torch.tensor(j),
        reg,
    )
    assert loss.ndim == 0
    loss.backward()

    assert np.isclose(loss.item(), expected_loss, rtol=1e-6, atol=1e-7)
    assert ego.grad is not None
    assert np.allclose(
        ego.grad.detach().numpy(), expected_grad, rtol=2e-4, atol=2e-6
    )


def test_batch_loss_nonidentity_matches_finite_differences():
    rng = np.random.default_rng(2026)
    nodes, dim = 4, 2
    mat = rng.normal(0.0, 0.4, (nodes, nodes)).astype(np.float32)
    mat_t = torch.tensor(mat)
    ego_np = rng.normal(0.0, 0.3, (nodes, dim)).astype(np.float32)
    u = torch.tensor([0, 1])
    i = torch.tensor([2, 3])
    j = torch.tensor([3, 2])
    reg = 0.2

    def propagate(e):
        return mat_t @ e

    ego = torch.tensor(ego_np, dtype=torch.float32, requires_grad=True)
    loss = batch_loss(ego, propagate, u, i, j, reg)
    loss.backward()
    grad = ego.grad.detach().numpy()

    def eval_loss(values):
        with torch.no_grad():
            return batch_loss(
                torch.tensor(values, dtype=torch.float32),
                propagate,
                u,
                i,
                j,
                reg,
            ).item()

    eps = 1e-3
    numeric = np.zeros_like(ego_np)
    for row in range(nodes):
        for col in range(dim):
            plus = ego_np.copy()
            minus = ego_np.copy()
            plus[row, col] += eps
            minus[row, col] -= eps
            numeric[row, col] = (eval_loss(plus) - eval_loss(minus)) / (2 * eps)

    assert np.allclose(grad, numeric, rtol=5e-3, atol=5e-4)
