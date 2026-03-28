"""End-to-end training script for the DFT-style GNN tutorial."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

from config import get_config
from dataset import get_datasets
from model import build_model
from utils import TargetScaler, plot_pred_vs_true, set_seed


def train_one_epoch(model, loader, optimizer, criterion, device) -> float:
    model.train()
    total_loss = 0.0
    total_graphs = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        preds = model(batch)
        loss = criterion(preds, batch.y.view(-1))
        loss.backward()
        optimizer.step()

        num_graphs = batch.num_graphs
        total_loss += loss.item() * num_graphs
        total_graphs += num_graphs

    return total_loss / max(total_graphs, 1)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_graphs = 0
    preds, targets = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch)
            target = batch.y.view(-1)
            loss = criterion(pred, target)
            total_loss += loss.item() * batch.num_graphs
            total_graphs += batch.num_graphs
            preds.append(pred.cpu())
            targets.append(target.cpu())

    if total_graphs == 0:
        return math.nan, torch.tensor([]), torch.tensor([])

    preds = torch.cat(preds)
    targets = torch.cat(targets)
    avg_loss = total_loss / total_graphs
    return avg_loss, preds, targets


def compute_metrics(
    preds_scaled: torch.Tensor, targets_scaled: torch.Tensor, scaler: TargetScaler
):
    preds = scaler.inverse_transform_tensor(preds_scaled)
    targets = scaler.inverse_transform_tensor(targets_scaled)
    diff = preds - targets
    mae = diff.abs().mean().item()
    rmse = torch.sqrt((diff**2).mean()).item()
    return mae, rmse, targets.numpy(), preds.numpy()


def main() -> None:
    cfg = get_config()
    set_seed(cfg.random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(cfg.data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Run `python src/download_data.py` first."
        )

    train_loader, val_loader, scaler = get_datasets(cfg)

    model = build_model(cfg, edge_dim=cfg.num_rbf).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    criterion = nn.MSELoss()

    for epoch in range(1, cfg.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_preds_scaled, val_targets_scaled = evaluate(
            model, val_loader, criterion, device
        )
        mae, rmse, _, _ = compute_metrics(val_preds_scaled, val_targets_scaled, scaler)
        print(
            f"Epoch {epoch:03d} | train loss: {train_loss:.4f} | "
            f"val loss: {val_loss:.4f} | val MAE: {mae:.4f} | val RMSE: {rmse:.4f}"
        )

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / "gnn.pt"
    torch.save(model.state_dict(), model_path)

    _, val_preds_scaled, val_targets_scaled = evaluate(model, val_loader, criterion, device)
    mae, rmse, y_true, y_pred = compute_metrics(val_preds_scaled, val_targets_scaled, scaler)
    print(f"Final metrics -> Val MAE: {mae:.4f}, Val RMSE: {rmse:.4f}")

    outputs_dir = Path("outputs")
    outputs_dir.mkdir(exist_ok=True)
    plot_path = outputs_dir / "pred_vs_true.png"
    plot_pred_vs_true(y_true, y_pred, plot_path)
    print(f"Saved prediction plot to {plot_path}")


if __name__ == "__main__":
    main()
