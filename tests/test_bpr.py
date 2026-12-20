"""Tests for the shared PyTorch BPR loss and trainer."""

import numpy as np
import torch
from scipy.sparse import csr_matrix

import viwiki.shared.bpr as bpr
from viwiki.shared.bpr import batch_loss
from viwiki.shared.sampling import bpr_negatives


def _five_positive_fixture():
    U, I, dim = 2, 5, 3
    train = csr_matrix(
        np.array(
            [[1, 1, 1, 0, 0], [1, 0, 0, 1, 0]],
            dtype=np.float32,
        )
    )
    known = csr_matrix(
        np.array(
            [[1, 1, 1, 0, 1], [1, 0, 0, 1, 1]],
            dtype=np.float32,
        )
    )
    return U, I, dim, train, known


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


def test_train_bpr_one_batch_matches_first_adam_step():
    U, I, dim = 2, 4, 3
    train = csr_matrix(np.array([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=np.float32))
    known = csr_matrix(np.array([[1, 1, 1, 0], [1, 1, 1, 0]], dtype=np.float32))
    epochs, batch_size, lr, reg, seed = 1, 16, 0.01, 0.1, 2026

    rng = np.random.default_rng(seed)
    initial = rng.normal(0.0, 0.05, (U + I, dim)).astype(np.float32)

    u, i_local = train.nonzero()
    j_local = np.full_like(i_local, 3)
    u = u.astype(np.int64)
    i = i_local.astype(np.int64) + U
    j = j_local.astype(np.int64) + U
    batch = len(u)

    delta = np.sum(initial[u] * (initial[i] - initial[j]), axis=1)
    s = -1.0 / (1.0 + np.exp(delta)) / batch
    grad = np.zeros_like(initial, dtype=np.float32)
    for k in range(batch):
        grad[i[k]] += s[k] * initial[u[k]]
        grad[j[k]] -= s[k] * initial[u[k]]
        grad[u[k]] += s[k] * (initial[i[k]] - initial[j[k]])
    counts = np.zeros(U + I, dtype=np.float32)
    for rows in (u, i, j):
        np.add.at(counts, rows, np.float32(1.0))
    grad += np.float32(reg) * counts[:, None] * initial / np.float32(batch)

    expected = initial - np.float32(lr) * grad / (
        np.abs(grad) + np.float32(1e-8)
    )

    z = bpr.train_bpr(
        train,
        known,
        lambda e: e,
        dim=dim,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        reg=reg,
        seed=seed,
    )

    np.testing.assert_allclose(z, expected, rtol=2e-5, atol=2e-6)


def test_train_bpr_rng_order_known_mask_and_last_batch(monkeypatch):
    U, I, dim, train, known = _five_positive_fixture()
    assert train.nnz == 5
    assert known.nnz > train.nnz
    epochs, batch_size, lr, reg, seed = 2, 2, 0.01, 0.1, 2026

    rng = np.random.default_rng(seed)
    rng.normal(0.0, 0.05, (U + I, dim))
    pos_u, pos_i = train.nonzero()
    expected = []
    for _ in range(epochs):
        perm = rng.permutation(train.nnz)
        for start in range(0, train.nnz, batch_size):
            idx = perm[start : start + batch_size]
            u = pos_u[idx].astype(np.int64)
            j_local = bpr_negatives(rng, u, known)
            expected.append(
                (
                    u,
                    (pos_i[idx] + U).astype(np.int64),
                    (j_local + U).astype(np.int64),
                )
            )

    recorded = []
    real_batch_loss = bpr.batch_loss

    def recording_proxy(ego, propagate, u, i, j, reg_):
        recorded.append(
            tuple(t.detach().cpu().numpy().copy() for t in (u, i, j))
        )
        return real_batch_loss(ego, propagate, u, i, j, reg_)

    monkeypatch.setattr(bpr, "batch_loss", recording_proxy)
    bpr.train_bpr(
        train,
        known,
        lambda e: e,
        dim=dim,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        reg=reg,
        seed=seed,
    )

    assert len(recorded) == len(expected)
    assert [len(u) for u, _, _ in recorded] == [2, 2, 1, 2, 2, 1]
    assert len(recorded[-1][0]) == 1
    for (rec_u, rec_i, rec_j), (exp_u, exp_i, exp_j) in zip(recorded, expected):
        np.testing.assert_array_equal(rec_u, exp_u)
        np.testing.assert_array_equal(rec_i, exp_i)
        np.testing.assert_array_equal(rec_j, exp_j)
        assert np.all(rec_u >= 0) and np.all(rec_u < U)
        assert np.all(rec_i >= U) and np.all(rec_i < U + I)
        assert np.all(rec_j >= U) and np.all(rec_j < U + I)
        local_j = rec_j - U
        assert np.all(local_j >= 0) and np.all(local_j < I)
        hit = known[np.asarray(rec_u), np.asarray(local_j)]
        assert not np.any(np.asarray(hit).reshape(-1).astype(bool))


def test_train_bpr_two_epochs_matches_numpy_adam():
    U, I, dim, train, known = _five_positive_fixture()
    epochs, batch_size, lr, reg, seed = 2, 2, 0.01, 0.1, 2026
    scale = 2.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    rng = np.random.default_rng(seed)
    e = (
        rng.normal(0.0, 0.05, (U + I, dim))
        .astype(np.float32)
        .astype(np.float64)
    )
    m = np.zeros_like(e)
    v = np.zeros_like(e)
    t = 0
    pos_u, pos_i = train.nonzero()
    for _ in range(epochs):
        perm = rng.permutation(train.nnz)
        for start in range(0, train.nnz, batch_size):
            idx = perm[start : start + batch_size]
            u = pos_u[idx]
            i = (pos_i[idx] + U).astype(np.int64)
            j = (bpr_negatives(rng, u, known) + U).astype(np.int64)
            z = scale * e
            delta = np.sum(z[u] * (z[i] - z[j]), axis=1)
            b = len(u)
            s = -1.0 / (1.0 + np.exp(delta)) / b
            grad_z = np.zeros_like(e)
            np.add.at(grad_z, i, s[:, None] * z[u])
            np.add.at(grad_z, j, -s[:, None] * z[u])
            np.add.at(grad_z, u, s[:, None] * (z[i] - z[j]))
            counts = np.zeros(U + I)
            for rows in (u, i, j):
                np.add.at(counts, rows, 1.0)
            grad = scale * grad_z + reg * counts[:, None] * e / b
            t += 1
            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * grad * grad
            m_hat = m / (1.0 - beta1**t)
            v_hat = v / (1.0 - beta2**t)
            e = e - lr * m_hat / (np.sqrt(v_hat) + eps)
    expected_z = (scale * e).astype(np.float32)

    calls = []

    def recording_propagate(ego):
        out = ego * scale
        calls.append(
            (
                torch.is_grad_enabled(),
                out.requires_grad,
                ego.detach().cpu().numpy().copy(),
                out.detach().cpu().numpy().copy(),
            )
        )
        return out

    z = bpr.train_bpr(
        train,
        known,
        recording_propagate,
        dim=dim,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        reg=reg,
        seed=seed,
    )
    z_again = bpr.train_bpr(
        train,
        known,
        lambda embed: embed * scale,
        dim=dim,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        reg=reg,
        seed=seed,
    )

    assert z.dtype == np.float32
    assert z.flags["C_CONTIGUOUS"]
    assert z.shape == (U + I, dim)
    assert z.tobytes() == z_again.tobytes()
    np.testing.assert_allclose(z, expected_z, rtol=3e-4, atol=3e-5)

    n_batches = epochs * ((train.nnz + batch_size - 1) // batch_size)
    assert len(calls) == n_batches + 1
    assert all(grad_on and out_req for grad_on, out_req, _, _ in calls[:-1])
    final_grad_on, final_out_req, final_in, final_out = calls[-1]
    assert not final_grad_on
    assert not final_out_req
    assert np.array_equal(final_out, z)
    np.testing.assert_allclose(final_in, e.astype(np.float32), rtol=3e-4, atol=3e-5)
    assert not np.allclose(final_in, calls[-2][2])
    assert not np.allclose(final_out, final_in)


def test_batch_loss_nonidentity_penalizes_original_ego_not_propagated_z():
    ego_np = np.array(
        [
            [0.4, -0.2],
            [-0.3, 0.5],
            [0.6, 0.1],
            [0.2, -0.7],
        ],
        dtype=np.float32,
    )
    u = np.array([0, 1])
    i = np.array([2, 3])
    j = np.array([3, 2])
    reg = 0.2
    scale = 2.0
    ego64 = ego_np.astype(np.float64)
    z_np = scale * ego64

    delta = np.sum(z_np[u] * (z_np[i] - z_np[j]), axis=1)
    ego_l2 = (
        np.sum(ego64[u] ** 2) + np.sum(ego64[i] ** 2) + np.sum(ego64[j] ** 2)
    )
    z_l2 = np.sum(z_np[u] ** 2) + np.sum(z_np[i] ** 2) + np.sum(z_np[j] ** 2)
    expected_loss = np.mean(np.logaddexp(0.0, -delta)) + reg * ego_l2 / (
        2 * len(u)
    )
    wrong_l2_loss = np.mean(np.logaddexp(0.0, -delta)) + reg * z_l2 / (2 * len(u))
    assert abs(expected_loss - wrong_l2_loss) > 1e-3

    s = -1.0 / (1.0 + np.exp(delta)) / len(u)
    grad_z = np.zeros_like(ego64)
    for k in range(len(u)):
        grad_z[i[k]] += s[k] * z_np[u[k]]
        grad_z[j[k]] -= s[k] * z_np[u[k]]
        grad_z[u[k]] += s[k] * (z_np[i[k]] - z_np[j[k]])
    counts = np.zeros(len(ego_np))
    for rows in (u, i, j):
        np.add.at(counts, rows, 1.0)
    expected_grad = scale * grad_z + reg * counts[:, None] * ego64 / len(u)

    ego = torch.tensor(ego_np, dtype=torch.float32, requires_grad=True)
    loss = batch_loss(
        ego,
        lambda e: scale * e,
        torch.tensor(u),
        torch.tensor(i),
        torch.tensor(j),
        reg,
    )
    loss.backward()

    assert np.isclose(loss.item(), expected_loss, rtol=1e-6, atol=1e-7)
    assert np.allclose(
        ego.grad.detach().numpy(), expected_grad, rtol=2e-4, atol=2e-6
    )
