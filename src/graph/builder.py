"""
FraudMap graph builder.

Converts transaction records into a PyTorch Geometric graph: accounts are nodes,
transfers are directed edges. Nodes get 24 features, edges get 4.
"""

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from src.core.constants import EDGE_FEATURE_DIM, NODE_FEATURE_DIM, TIME_WINDOWS
from src.core.logger import get_logger

logger = get_logger(__name__)


class TransactionGraphBuilder:
    """Builds PyG graph data from transaction DataFrames."""

    def __init__(self):
        self._account_to_idx: dict[str, int] = {}

    def build_from_dataframe(
        self, transactions_df: pd.DataFrame, labels_df: pd.DataFrame | None = None
    ) -> Data:
        """Build a PyG Data object from transactions.

        Args:
            transactions_df: DataFrame with columns:
                - source_account, target_account
                - amount: float
                - timestamp: datetime, or a number of Unix seconds
                - channel, location_code: optional
            labels_df: Optional DataFrame with columns account and label (0=legit, 1=fraud).

        Returns:
            Data with x, edge_index, edge_attr, and y when labels are given.
        """
        df = transactions_df.reset_index(drop=True)
        accounts = pd.Index(
            sorted(set(df["source_account"]) | set(df["target_account"])), name="account"
        )
        self._account_to_idx = {account: i for i, account in enumerate(accounts)}
        source = accounts.get_indexer(df["source_account"])
        target = accounts.get_indexer(df["target_account"])
        timestamps = self._parse_timestamps(df["timestamp"])

        y = None
        if labels_df is not None:
            labels = labels_df.set_index("account")["label"].reindex(accounts).fillna(0)
            y = torch.from_numpy(labels.to_numpy(np.int64, copy=True))

        data = Data(
            x=self._node_features(df, source, target, timestamps, len(accounts)),
            edge_index=torch.from_numpy(np.stack([source, target]).astype(np.int64)),
            edge_attr=self._edge_features(df, source, target, timestamps),
            y=y,
            num_nodes=len(accounts),
        )
        logger.info("graph_built", num_nodes=data.num_nodes, num_edges=data.num_edges)
        return data

    @staticmethod
    def _parse_timestamps(column: pd.Series) -> pd.Series:
        if pd.api.types.is_numeric_dtype(column):
            return pd.to_datetime(column, unit="s")
        return pd.to_datetime(column)

    def _node_features(
        self,
        df: pd.DataFrame,
        source: np.ndarray,
        target: np.ndarray,
        timestamps: pd.Series,
        num_nodes: int,
    ) -> torch.Tensor:
        """Compute 24 features per account, standardized over all accounts.

        [0-2]   Transaction count in the last 24h, 7d, 30d
        [3-5]   Total amount, same windows
        [6-8]   Mean amount, same windows
        [9-11]  Std of amount, same windows
        [12]    Share of transactions between 00:00 and 06:00
        [13]    Share of transactions on weekends
        [14]    Account age in days since the first transaction
        [15]    Net flow (total received - total sent)
        [16-18] Unique counterparties in the last 24h, 7d, 30d
        [19]    Number of channels used
        [20]    Number of locations used
        [21]    Largest transaction / total amount
        [22]    In-degree
        [23]    Out-degree

        Windows are measured back from the newest transaction in the data.
        """
        # One row per (account, transaction): each transfer appears for both sides.
        events = pd.DataFrame(
            {
                "account": np.concatenate([source, target]),
                "counterparty": np.concatenate([target, source]),
                "amount": np.tile(df["amount"].to_numpy(np.float64), 2),
                "age": np.tile((timestamps.max() - timestamps).dt.total_seconds(), 2),
                "night": np.tile(timestamps.dt.hour < 6, 2),
                "weekend": np.tile(timestamps.dt.day_of_week >= 5, 2),
            }
        )
        for column in ("channel", "location_code"):
            if column in df.columns:
                events[column] = np.tile(df[column].astype("category").cat.codes, 2)

        features = np.zeros((num_nodes, NODE_FEATURE_DIM), dtype=np.float64)

        def put(column: int, values: pd.Series) -> None:
            features[values.index.to_numpy(), column] = values.fillna(0).to_numpy()

        for i, seconds in enumerate(TIME_WINDOWS.values()):
            window = events[events["age"] <= seconds].groupby("account")
            put(i, window.size())
            put(3 + i, window["amount"].sum())
            put(6 + i, window["amount"].mean())
            put(9 + i, window["amount"].std())
            put(16 + i, window["counterparty"].nunique())

        by_account = events.groupby("account")
        put(12, by_account["night"].mean())
        put(13, by_account["weekend"].mean())
        put(14, by_account["age"].max() / 86400)
        if "channel" in events:
            put(19, by_account["channel"].nunique())
        if "location_code" in events:
            put(20, by_account["location_code"].nunique())
        total = by_account["amount"].sum()
        put(21, by_account["amount"].max() / total.where(total > 0))

        amounts = df["amount"].to_numpy(np.float64)
        received = np.bincount(target, weights=amounts, minlength=num_nodes)
        sent = np.bincount(source, weights=amounts, minlength=num_nodes)
        features[:, 15] = received - sent
        features[:, 22] = np.bincount(target, minlength=num_nodes)
        features[:, 23] = np.bincount(source, minlength=num_nodes)

        std = features.std(axis=0, ddof=1) if num_nodes > 1 else np.ones(NODE_FEATURE_DIM)
        std[std == 0] = 1.0
        return torch.from_numpy(((features - features.mean(axis=0)) / std).astype(np.float32))

    @staticmethod
    def _edge_features(
        df: pd.DataFrame, source: np.ndarray, target: np.ndarray, timestamps: pd.Series
    ) -> torch.Tensor:
        """Compute 4 features per edge, each scaled to [0, 1].

        [0] Log amount
        [1] Time since the first transaction
        [2] Number of transfers between the same pair
        [3] Direction indicator, always 1.0
        """
        pair_count = df.groupby([source, target])["amount"].transform("size")
        columns = (
            np.log1p(df["amount"].to_numpy(np.float64)),
            (timestamps - timestamps.min()).dt.total_seconds().to_numpy(),
            pair_count.to_numpy(np.float64),
        )
        features = np.ones((len(df), EDGE_FEATURE_DIM), dtype=np.float32)
        for i, values in enumerate(columns):
            features[:, i] = values / values.max() if values.max() > 0 else 0.0
        return torch.from_numpy(features)

    @property
    def account_mapping(self) -> dict[str, int]:
        """Return the account-to-index mapping."""
        return self._account_to_idx.copy()

    @property
    def num_accounts(self) -> int:
        """Return the number of unique accounts."""
        return len(self._account_to_idx)
