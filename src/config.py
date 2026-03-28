"""Central configuration for the DFT-GNN tutorial project."""

from dataclasses import dataclass


@dataclass
class TrainConfig:
    """Holds the knobs we may want to tweak from a notebook or CLI."""

    data_path: str = "data/materials_small.csv"
    train_fraction: float = 0.8
    val_fraction: float = 0.2
    random_seed: int = 7

    # Graph construction
    neighbor_cutoff: float = 5.0  # Å cutoff for bonding graph
    num_rbf: int = 32  # Gaussian distance bases for edges

    # Model + optimization hyperparameters
    hidden_dim: int = 128
    num_message_passing_layers: int = 4
    dropout: float = 0.15
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 220
    batch_size: int = 32


def get_config() -> TrainConfig:
    """Return the default configuration instance."""

    return TrainConfig()
