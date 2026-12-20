"""Check the pinned PyTorch CPU backend independently of the S4 skeleton."""

import torch
from torch.nn import functional as F


def test_sparse_csr_backward_and_adam():
    # Symmetric normalized graph with one editor and two articles.
    dense = torch.tensor(
        [[0.0, 0.6, 0.8], [0.6, 0.0, 0.0], [0.8, 0.0, 0.0]],
        dtype=torch.float32,
    )
    graph = dense.to_sparse_csr()
    initial = torch.tensor([[0.1, 0.3], [-0.2, 0.4], [0.5, -0.7]])
    sparse_ego = initial.clone().requires_grad_()
    dense_ego = initial.clone().requires_grad_()

    def forward(ego, mm):
        first = mm(ego)
        final = (ego + first + mm(first)) / 3
        # Repeated editor and articles in a batch.
        u, i, j = [0, 0], [1, 2], [2, 1]
        delta = (final[u] * (final[i] - final[j])).sum(dim=1)
        loss = F.softplus(-delta).mean() + 0.01 * (
            ego[u].square().sum() + ego[i].square().sum() + ego[j].square().sum()
        ) / 2
        return final, loss

    sparse_z, sparse_loss = forward(sparse_ego, lambda e: torch.sparse.mm(graph, e))
    dense_z, dense_loss = forward(dense_ego, lambda e: dense @ e)
    sparse_loss.backward()
    dense_loss.backward()
    torch.testing.assert_close(sparse_z, dense_z)
    torch.testing.assert_close(sparse_loss, dense_loss)
    torch.testing.assert_close(sparse_ego.grad, dense_ego.grad)

    # Compare one library Adam step with the closed-form first update.
    grad = sparse_ego.grad.clone()
    opt = torch.optim.Adam([sparse_ego], lr=0.001, weight_decay=0, foreach=False, fused=False)
    opt.step()
    expected = initial - 0.001 * grad / (grad.abs() + 1e-8)
    torch.testing.assert_close(sparse_ego.detach(), expected)
