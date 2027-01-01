import pandas as pd
import pytest
import torch

from src.graph.builder import TransactionGraphBuilder


@pytest.fixture
def transactions():
    return pd.DataFrame(
        {
            "source_account": ["A", "A", "B", "C"],
            "target_account": ["B", "B", "C", "A"],
            "amount": [100.0, 300.0, 50.0, 10.0],
            # Saturday 03:00, Saturday 12:00, Monday 12:00, Monday 13:00
            "timestamp": pd.to_datetime(
                ["2026-01-03 03:00", "2026-01-03 12:00", "2026-01-05 12:00", "2026-01-05 13:00"]
            ),
            "channel": ["mobile", "atm", "mobile", "mobile"],
        }
    )


def order(column: torch.Tensor) -> list[int]:
    return column.argsort().tolist()


def test_shapes_and_edges(transactions):
    labels = pd.DataFrame({"account": ["B", "unknown"], "label": [1, 1]})
    builder = TransactionGraphBuilder()
    data = builder.build_from_dataframe(transactions, labels)
    assert builder.account_mapping == {"A": 0, "B": 1, "C": 2}
    assert data.x.shape == (3, 24)
    assert data.edge_attr.shape == (4, 4)
    assert data.edge_index.tolist() == [[0, 0, 1, 2], [1, 1, 2, 0]]
    assert data.y.tolist() == [0, 1, 0]
    assert torch.isfinite(data.x).all()


def test_node_features_are_standardized(transactions):
    x = TransactionGraphBuilder().build_from_dataframe(transactions).x
    used = x.abs().sum(0) > 0
    assert x.mean(0)[used].abs().max() < 1e-5
    assert x.std(0)[used].tolist() == pytest.approx([1.0] * int(used.sum()), abs=1e-5)


def test_feature_order_matches_the_data(transactions):
    x = TransactionGraphBuilder().build_from_dataframe(transactions).x
    # Net flow: A = 10 - 400, B = 400 - 50, C = 50 - 10
    assert order(x[:, 15]) == [0, 2, 1]
    # Night share: A = 1/3, B = 1/3, C = 0
    assert x[0, 12] == pytest.approx(x[1, 12].item())
    assert x[2, 12] < x[0, 12]
    # Transactions in the last 24h: A = 1, B = 1, C = 2
    assert x[2, 0] > x[0, 0]


def test_unix_seconds_give_the_same_graph(transactions):
    seconds = transactions.assign(
        timestamp=(transactions["timestamp"] - pd.Timestamp(0)) // pd.Timedelta(seconds=1)
    )
    a = TransactionGraphBuilder().build_from_dataframe(transactions)
    b = TransactionGraphBuilder().build_from_dataframe(seconds)
    assert torch.allclose(a.x, b.x)
    assert torch.allclose(a.edge_attr, b.edge_attr)


def test_edge_features(transactions):
    edge_attr = TransactionGraphBuilder().build_from_dataframe(transactions).edge_attr
    assert edge_attr[:, 0].max() == 1
    assert edge_attr[0, 1] == 0 and edge_attr[3, 1] == 1
    assert edge_attr[:, 2].tolist() == [1.0, 1.0, 0.5, 0.5]
