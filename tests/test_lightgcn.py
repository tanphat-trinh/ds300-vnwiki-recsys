"""M5 checks using a hand-normalized graph and the S4 call signature."""

from math import sqrt
from unittest.mock import patch

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix

from viwiki.api import Article, TrainData
from viwiki.models.lightgcn import LightGCN, _normalized_graph, _propagate
from viwiki.shared import bpr


@pytest.fixture
def train():
    matrix = csr_matrix([[1, 1, 0, 0], [0, 1, 1, 1], [0, 0, 0, 1]], dtype=np.float32)
    for array in (matrix.indptr, matrix.indices, matrix.data):
        array.flags.writeable = False
    return matrix


@pytest.fixture
def dense():
    # Editor degrees (2, 3, 1), article degrees (1, 2, 1, 2).
    block = torch.tensor(
        [
            [1 / sqrt(2), 1 / 2, 0, 0],
            [0, 1 / sqrt(6), 1 / sqrt(3), 1 / sqrt(6)],
            [0, 0, 0, 1 / sqrt(2)],
        ]
    )
    graph = torch.zeros(7, 7)
    graph[:3, 3:] = block
    graph[3:, :3] = block.T
    return graph


def test_normalized_graph_is_fixed_bipartite_csr(train, dense):
    graph = _normalized_graph(train)
    assert graph.layout == torch.sparse_csr and graph.dtype == torch.float32
    assert graph.crow_indices().dtype == graph.col_indices().dtype == torch.int64
    assert not graph.requires_grad
    assert graph._nnz() == 2 * train.nnz
    torch.testing.assert_close(graph.to_dense(), dense)
    np.testing.assert_array_equal(train.data, np.ones(train.nnz))


@pytest.mark.parametrize("layers", [1, 2, 3])
def test_sparse_layers_mean_and_gradient(train, dense, layers, monkeypatch):
    graph = _normalized_graph(train)
    ego = torch.arange(-7, 7, dtype=torch.float32).reshape(7, 2).requires_grad_()
    original = ego.detach().clone()
    outputs = []
    sparse_mm = torch.sparse.mm

    def record_layer(left, right):
        assert left is graph
        result = sparse_mm(left, right)
        outputs.append(result)
        return result

    monkeypatch.setattr(torch.sparse, "mm", record_layer)
    z = _propagate(graph, layers, ego)
    torch.testing.assert_close(ego, original)
    powers = [torch.linalg.matrix_power(dense, k) for k in range(layers + 1)]
    for output, power in zip(outputs, powers[1:], strict=True):
        torch.testing.assert_close(output, power @ original)
    mean = sum(powers) / (layers + 1)
    torch.testing.assert_close(z, mean @ original)

    # A nonuniform upstream gradient exposes missing paths through intermediate layers.
    upstream = torch.arange(14, dtype=torch.float32).reshape(7, 2).flip(0)
    z.backward(upstream)
    torch.testing.assert_close(ego.grad, mean.T @ upstream)


def test_isolated_nodes_keep_only_layer_zero():
    # A stored zero is not an edge. Only editor 0 and article 0 are connected.
    train = csr_matrix(([1.0, 0.0], [0, 1], [0, 1, 2]), shape=(2, 2), dtype=np.float32)
    graph = _normalized_graph(train)
    assert graph._nnz() == 2
    ego = torch.tensor([[1.0], [2.0], [5.0], [6.0]])
    expected = torch.tensor([[3.0], [1.0], [3.0], [3.0]])
    torch.testing.assert_close(_propagate(graph, 1, ego), expected)
    assert train.nnz == 2


@pytest.fixture
def data(train):
    items = np.array([11, 17, 39, 98])
    candidates = tuple(Article(i, i + 100, 10, "title", "lead") for i in items)
    known = train.maximum(csr_matrix(([1.0], ([0], [2])), shape=train.shape, dtype=np.float32))
    return TrainData(
        users=np.array([10, 20, 30]),
        items=items,
        train=train,
        last=train.astype(np.int64) * 10,
        known=known,
        historical=tuple(candidates[i] for i in train.indices),
        candidates=candidates,
    )


def test_fit_delegates_to_s4_and_scores_final_embeddings(data, dense):
    params = {"dim": 2, "epochs": 3, "batch_size": 4, "lr": 0.001, "reg": 0.0001, "seed": 7}
    config = {**params, "layers": 2}
    ego = torch.arange(14, dtype=torch.float32).reshape(7, 2)
    expected = ((ego + dense @ ego + dense @ (dense @ ego)) / 3).numpy()

    def stub(train, known, propagate, **kwargs):
        assert train is data.train and known is data.known
        assert kwargs == params
        # S4 calls the same map during training and once more with the final weights.
        initial = torch.zeros_like(ego, requires_grad=True)
        propagate(initial).sum().backward()
        assert torch.all(initial.grad > 0)
        with torch.no_grad():
            return propagate(ego).numpy()

    with patch.object(bpr, "train_bpr", autospec=True, side_effect=stub) as trainer:
        model = LightGCN()
        assert model.fit(data, config) is model
        trainer.assert_called_once()
        again = LightGCN().fit(data, config)

    assert config == {**params, "layers": 2}
    assert model.emb.dtype == np.float32 and model.emb.shape == (7, 2)
    np.testing.assert_allclose(model.emb, expected, rtol=1e-6)
    np.testing.assert_array_equal(model.emb, again.emb)
    batch = np.array([2, 0, 1])
    scores = model.score(batch)
    assert scores.shape == (3, 4) and np.isfinite(scores).all()
    # Include article zero and the known-only pair (0, 2). Masking belongs to the evaluator.
    np.testing.assert_allclose(scores, expected[batch] @ expected[3:].T, rtol=1e-6)
    np.testing.assert_allclose(model.score(np.array([0])), scores[1:2], rtol=1e-6)
    assert model.score(np.array([], dtype=np.int64)).shape == (0, 4)


@pytest.mark.parametrize("layers", [0, -1, 1.5, True])
def test_invalid_depth_rejected_before_training(data, layers):
    with pytest.raises(ValueError, match="layers"):
        LightGCN().fit(data, {"layers": layers})
