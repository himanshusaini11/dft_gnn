"""Dataset helpers for turning pymatgen structures into PyG graphs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Sequence, Tuple

import pandas as pd
import torch
from pymatgen.core import Structure
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, Subset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from config import TrainConfig
from utils import TargetScaler

MAX_ATOMIC_NUMBER = 94  # Cover almost all inorganic structures in Materials Project


class GaussianDistance:
    """Expands pairwise distances using Gaussian radial basis functions."""

    def __init__(self, cutoff: float, num_rbf: int) -> None:
        self.cutoff = cutoff
        self.centers = torch.linspace(0, cutoff, steps=num_rbf)
        delta = cutoff / max(num_rbf - 1, 1)
        self.gamma = delta if delta > 0 else 1.0

    def __call__(self, distances: torch.Tensor) -> torch.Tensor:
        if distances.ndim == 1:
            distances = distances.unsqueeze(-1)
        centers = self.centers.to(distances.device)
        diff = distances - centers
        return torch.exp(-0.5 * (diff / self.gamma) ** 2)


def structure_to_graph(
    structure: Structure, cutoff: float, distance_expander: GaussianDistance
) -> Data:
    """Convert a pymatgen Structure into a PyG graph with periodic neighbors."""

    atomic_numbers = torch.tensor([int(site.specie.Z) for site in structure], dtype=torch.long)

    center_idx, neighbor_idx, _, distances = structure.get_neighbor_list(r=cutoff)
    if len(center_idx) == 0:
        edge_index = torch.tensor([[0], [0]], dtype=torch.long)
        dist_tensor = torch.tensor([cutoff], dtype=torch.float32)
    else:
        edge_index = torch.tensor(
            [center_idx, neighbor_idx], dtype=torch.long
        ).contiguous()
        dist_tensor = torch.tensor(distances, dtype=torch.float32)

    edge_attr = distance_expander(dist_tensor)

    data = Data(
        x=atomic_numbers.unsqueeze(-1).float() / MAX_ATOMIC_NUMBER,
        z=atomic_numbers,
        edge_index=edge_index,
        edge_attr=edge_attr,
    )
    return data


class MaterialsDataset(Dataset):
    """PyTorch dataset that parses structures once and caches the graphs."""

    def __init__(self, csv_path: str | Path, cutoff: float, num_rbf: int) -> None:
        self.csv_path = Path(csv_path)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Could not find dataset at {self.csv_path}")

        df = pd.read_csv(self.csv_path)
        distance_expander = GaussianDistance(cutoff=cutoff, num_rbf=num_rbf)
        self.graphs: List[Data] = []
        self.targets: List[float] = []
        for row in df.itertuples():
            structure_dict = json.loads(row.structure)
            structure = Structure.from_dict(structure_dict)
            graph = structure_to_graph(structure, cutoff, distance_expander)
            target = float(row.target)
            graph.y = torch.tensor([target], dtype=torch.float32)
            graph.y_raw = graph.y.clone()
            graph.material_id = row.material_id
            graph.formula = row.formula
            self.graphs.append(graph)
            self.targets.append(target)

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.graphs)

    def __getitem__(self, idx: int) -> Data:
        return self.graphs[idx].clone()

    def get_targets(self, indices: Sequence[int]) -> List[float]:
        return [self.targets[i] for i in indices]

    def apply_target_scaler(self, scaler: TargetScaler) -> None:
        for graph in self.graphs:
            scaled = scaler.transform_value(float(graph.y_raw.item()))
            graph.y = torch.tensor([scaled], dtype=torch.float32)


def get_datasets(cfg: TrainConfig) -> Tuple[DataLoader, DataLoader, TargetScaler]:
    """Return train/validation DataLoaders along with the fitted target scaler."""

    dataset = MaterialsDataset(
        csv_path=cfg.data_path,
        cutoff=cfg.neighbor_cutoff,
        num_rbf=cfg.num_rbf,
    )
    indices = list(range(len(dataset)))

    val_fraction = cfg.val_fraction
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be within (0, 1)")

    train_fraction = cfg.train_fraction
    if not math.isclose(train_fraction + val_fraction, 1.0, rel_tol=1e-3):
        train_fraction = 1.0 - val_fraction

    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_fraction,
        train_size=train_fraction,
        random_state=cfg.random_seed,
        shuffle=True,
    )

    scaler = TargetScaler().fit(dataset.get_targets(train_idx))
    dataset.apply_target_scaler(scaler)

    train_subset = Subset(dataset, train_idx)
    val_subset = Subset(dataset, val_idx)

    train_loader = DataLoader(train_subset, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=cfg.batch_size, shuffle=False)
    return train_loader, val_loader, scaler
