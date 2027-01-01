import numpy as np
import pandas as pd
import pytest
import torch

from src.data.elliptic import (
    TEST_STEPS,
    TRAIN_STEPS,
    VAL_STEPS,
    build_step_graphs,
    labeled_arrays,
    preprocess,
)


def make_tensors():
    return {
        "node_features": torch.tensor([[1.0], [3.0], [5.0], [100.0], [200.0]]),
        "edge_index": torch.tensor([[0, 1, 3], [1, 2, 4]]),
        "labels": torch.tensor([1, 2, 0, 1, 2]),
        "time_steps": torch.tensor([1, 1, 1, 2, 2]),
    }


def test_splits_cover_all_steps_in_order():
    assert [*TRAIN_STEPS, *VAL_STEPS, *TEST_STEPS] == list(range(1, 50))


def test_labels_and_unknown_mask():
    graph = build_step_graphs(make_tensors(), train_steps=[1])[1]
    assert graph.y.tolist() == [1, 0, 0]
    assert graph.labeled_mask.tolist() == [True, True, False]
    assert labeled_arrays([graph])[1].tolist() == [1, 0]


def test_scaling_uses_training_steps_only():
    graphs = build_step_graphs(make_tensors(), train_steps=[1])
    assert graphs[1].x.mean().item() == pytest.approx(0, abs=1e-6)
    assert graphs[2].x.squeeze().tolist() == pytest.approx([48.5, 98.5])


def test_edges_are_local_to_each_step():
    directed = build_step_graphs(make_tensors(), train_steps=[1], undirected=False)
    assert directed[2].edge_index.tolist() == [[0], [1]]
    undirected = build_step_graphs(make_tensors(), train_steps=[1])
    assert undirected[2].num_edges == 2


def test_cross_step_edge_is_rejected():
    tensors = make_tensors()
    tensors["edge_index"] = torch.tensor([[0], [3]])
    with pytest.raises(ValueError, match="between time steps"):
        build_step_graphs(tensors, train_steps=[1])


def test_preprocess_maps_ids_and_labels(tmp_path):
    pd.DataFrame([[30, 1, 0.5, 1.5], [10, 1, 2.5, 3.5], [20, 2, 4.5, 5.5]]).to_csv(
        tmp_path / "elliptic_txs_features.csv", header=False, index=False
    )
    pd.DataFrame({"txId1": [10, 99], "txId2": [30, 10]}).to_csv(
        tmp_path / "elliptic_txs_edgelist.csv", index=False
    )
    pd.DataFrame({"txId": [10, 20, 30], "class": ["1", "unknown", "2"]}).to_csv(
        tmp_path / "elliptic_txs_classes.csv", index=False
    )
    out = preprocess(tmp_path, tmp_path / "out")
    assert out["labels"].tolist() == [2, 1, 0]
    assert out["edge_index"].tolist() == [[1], [0]]
    assert out["time_steps"].tolist() == [1, 1, 2]
    np.testing.assert_allclose(out["node_features"][0], [0.5, 1.5])
