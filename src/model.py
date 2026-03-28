"""Graph neural network model definition."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GINEConv, global_mean_pool

from config import TrainConfig
from dataset import MAX_ATOMIC_NUMBER


def _build_gine_mlp(hidden_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(hidden_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
    )


class CrystalGNN(nn.Module):
    """Edge-aware GNN for crystal property regression."""

    def __init__(self, hidden_dim: int, num_layers: int, dropout: float, edge_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(MAX_ATOMIC_NUMBER + 1, hidden_dim)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            conv = GINEConv(_build_gine_mlp(hidden_dim), edge_dim=edge_dim, train_eps=True)
            self.convs.append(conv)
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = dropout
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, data):  # pragma: no cover - exercised in training
        z = data.z
        x = self.embedding(z)
        edge_index = data.edge_index
        edge_attr = data.edge_attr

        for conv, norm in zip(self.convs, self.norms):
            x = conv(x, edge_index, edge_attr)
            x = norm(x)
            x = F.silu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        graph_emb = global_mean_pool(x, data.batch)
        out = self.head(graph_emb)
        return out.view(-1)


def build_model(cfg: TrainConfig, edge_dim: int) -> CrystalGNN:
    """Factory that instantiates the model using config defaults."""

    return CrystalGNN(
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_message_passing_layers,
        dropout=cfg.dropout,
        edge_dim=edge_dim,
    )
