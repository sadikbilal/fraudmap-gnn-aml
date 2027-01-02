"""Neural baselines with the same interface as FraudMapGNN."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import BatchNorm, SAGEConv


class GraphSAGE(nn.Module):
    """Plain GraphSAGE node classifier."""

    def __init__(
        self, in_channels: int, hidden_channels: int = 256, layers: int = 2, dropout: float = 0.3
    ):
        super().__init__()
        self.dropout = dropout
        sizes = [in_channels] + [hidden_channels] * layers
        self.convs = nn.ModuleList(SAGEConv(a, b) for a, b in zip(sizes, sizes[1:]))
        self.norms = nn.ModuleList(BatchNorm(hidden_channels) for _ in range(layers))
        self.out = nn.Linear(hidden_channels, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for conv, norm in zip(self.convs, self.norms):
            x = F.relu(norm(conv(x, edge_index)))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return torch.sigmoid(self.out(x))


class MLP(nn.Module):
    """Feature-only network. It ignores the edges, so it shows what the graph adds."""

    def __init__(self, in_channels: int, hidden_channels: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor | None = None) -> torch.Tensor:
        return torch.sigmoid(self.net(x))
