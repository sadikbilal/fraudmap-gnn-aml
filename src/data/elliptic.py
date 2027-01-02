"""
Elliptic dataset: preprocessing, loading and temporal splits.

The graph is made of 49 time steps and no edge crosses from one step to another.
Each step can therefore be used as one exact mini-batch, without neighbor sampling.
"""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

UNKNOWN, ILLICIT, LICIT = 0, 1, 2

TRAIN_STEPS = range(1, 30)
VAL_STEPS = range(30, 35)
TEST_STEPS = range(35, 50)

TENSOR_NAMES = ("node_features", "edge_index", "labels", "time_steps")


def preprocess(raw_dir: Path, out_dir: Path) -> dict[str, torch.Tensor]:
    """Convert the three raw CSV files to tensors and save them in ``out_dir``."""
    features = pd.read_csv(raw_dir / "elliptic_txs_features.csv", header=None)
    edges = pd.read_csv(raw_dir / "elliptic_txs_edgelist.csv")
    classes = pd.read_csv(raw_dir / "elliptic_txs_classes.csv", dtype={"class": str})

    # Columns: txId, time step, then 165 features.
    tx_index = pd.Index(features.iloc[:, 0])
    source = tx_index.get_indexer(edges.iloc[:, 0])
    target = tx_index.get_indexer(edges.iloc[:, 1])
    known = (source >= 0) & (target >= 0)

    label_by_tx = classes.set_index("txId")["class"].map(
        {"unknown": UNKNOWN, "1": ILLICIT, "2": LICIT}
    )
    labels = label_by_tx.reindex(tx_index).fillna(UNKNOWN).to_numpy(np.int64)

    tensors = {
        "node_features": torch.from_numpy(features.iloc[:, 2:].to_numpy(np.float32, copy=True)),
        "edge_index": torch.from_numpy(np.stack([source[known], target[known]]).astype(np.int64)),
        "labels": torch.from_numpy(labels.copy()),
        "time_steps": torch.from_numpy(features.iloc[:, 1].to_numpy(np.int64, copy=True)),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, tensor in tensors.items():
        torch.save(tensor, out_dir / f"{name}.pt")
    return tensors


def load_tensors(processed_dir: Path) -> dict[str, torch.Tensor]:
    """Load the tensors written by :func:`preprocess`."""
    missing = [n for n in TENSOR_NAMES if not (processed_dir / f"{n}.pt").exists()]
    if missing:
        raise FileNotFoundError(
            f"{processed_dir} is missing {missing}. Run: python data/scripts/download_elliptic.py"
        )
    return {n: torch.load(processed_dir / f"{n}.pt", weights_only=True) for n in TENSOR_NAMES}


def build_step_graphs(
    tensors: dict[str, torch.Tensor],
    train_steps: Iterable[int] = TRAIN_STEPS,
    undirected: bool = True,
) -> dict[int, Data]:
    """Split the dataset into one graph per time step.

    Each graph has ``y`` (1 = illicit, 0 = licit or unknown) and ``labeled_mask``,
    which is False for unknown nodes. Unknown nodes still pass messages, but they
    must not be used in a loss or a metric.

    Features are standardized with statistics from ``train_steps`` only.
    """
    x, edge_index = tensors["node_features"], tensors["edge_index"]
    labels, steps = tensors["labels"], tensors["time_steps"]

    if not torch.equal(steps[edge_index[0]], steps[edge_index[1]]):
        raise ValueError("Found edges between time steps; steps cannot be split safely.")

    in_train = torch.isin(steps, torch.tensor(list(train_steps)))
    mean, std = x[in_train].mean(0), x[in_train].std(0)
    x = (x - mean) / std.clamp_min(1e-6)

    graphs = {}
    local_index = torch.empty_like(steps)
    edge_steps = steps[edge_index[0]]
    for step in steps.unique().tolist():
        nodes = (steps == step).nonzero().squeeze(1)
        local_index[nodes] = torch.arange(len(nodes))
        edges = local_index[edge_index[:, edge_steps == step]]
        if undirected:
            edges = to_undirected(edges, num_nodes=len(nodes))
        graphs[step] = Data(
            x=x[nodes],
            edge_index=edges,
            y=(labels[nodes] == ILLICIT).long(),
            labeled_mask=labels[nodes] != UNKNOWN,
        )
    return graphs


def select(graphs: dict[int, Data], steps: Iterable[int]) -> list[Data]:
    """Return the graphs of the given time steps, in order."""
    return [graphs[s] for s in steps]


def labeled_arrays(graphs: list[Data]) -> tuple[np.ndarray, np.ndarray]:
    """Return features and labels of the labeled nodes, for non-graph models."""
    x = torch.cat([g.x[g.labeled_mask] for g in graphs])
    y = torch.cat([g.y[g.labeled_mask] for g in graphs])
    return x.cpu().numpy(), y.cpu().numpy()
