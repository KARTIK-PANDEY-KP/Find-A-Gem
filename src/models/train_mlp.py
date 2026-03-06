"""Train MemeTrans MLP models for safety and pump prediction.

Architecture (from MemeTrans paper):
  Input(122) → Linear(512) → BN → ReLU → Dropout(0.2)
             → Linear(256) → BN → ReLU → Dropout(0.2)
             → Linear(1) → Sigmoid

Two models trained:
  Safety MLP: predicts P(rug) — label "high" = 1
  Pump MLP:   predicts P(50%+ return) — return_ratio > 0.5 = 1

Usage:
    uv run python -m src.models.train_mlp
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import average_precision_score, classification_report
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

DATASET_PATH = Path(__file__).resolve().parents[2] / "MemeTrans" / "data" / "feat_label.csv"
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "models"

RANDOM_SEED = 42
PUMP_THRESHOLD = 0.50


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int] | None = None, dropout: float = 0.2):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 256]
        layers: list[nn.Module] = []
        in_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATASET_PATH)
    df = df[(df["group3_time_span_valid"] >= 60) & (df["group3_holder_num"] >= 100)]
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    return df


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return sorted(c for c in df.columns if c.startswith("group"))


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
    epochs: int = 50,
    batch_size: int = 512,
    lr: float = 1e-3,
) -> tuple[MLP, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n  Training {model_name} on {device}")

    X_train_t = torch.from_numpy(X_train).float()
    y_train_t = torch.from_numpy(y_train).float()
    X_test_t = torch.from_numpy(X_test).float()

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=batch_size, shuffle=True,
    )

    input_dim = X_train.shape[1]
    model = MLP(input_dim).to(device)

    pos_count = y_train.sum()
    neg_count = len(y_train) - pos_count
    pos_weight = torch.tensor(neg_count / (pos_count + 1e-8), dtype=torch.float32).to(device)
    print(f"  pos_weight: {pos_weight.item():.2f}  (pos={int(pos_count)}, neg={int(neg_count)})")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_auprc = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * bx.size(0)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            logits = model(X_test_t.to(device))
            probs = torch.sigmoid(logits).cpu().numpy()

        auprc = average_precision_score(y_test, probs)

        if epoch % 10 == 0 or epoch == 1:
            avg_loss = total_loss / len(X_train_t)
            print(f"  Epoch {epoch:3d}/{epochs}  loss={avg_loss:.4f}  AUPRC={auprc:.4f}")

        if auprc > best_auprc:
            best_auprc = auprc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)
    model = model.cpu()
    model.eval()

    with torch.no_grad():
        final_probs = torch.sigmoid(model(X_test_t)).numpy()
    final_preds = (final_probs >= 0.5).astype(int)

    print(f"\n  {model_name} — Best AUPRC: {best_auprc:.4f}")
    print(classification_report(y_test, final_preds, digits=4))

    return model, best_auprc


def save_mlp_artifact(
    name: str,
    model: MLP,
    scaler: StandardScaler,
    feature_cols: list[str],
    auprc: float,
):
    artifact = {
        "state_dict": model.state_dict(),
        "input_dim": len(feature_cols),
        "hidden_dims": [512, 256],
        "dropout": 0.2,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "auprc": auprc,
        "model_type": "mlp",
    }
    path = OUTPUT_DIR / f"{name}.pkl"
    with open(path, "wb") as f:
        pickle.dump(artifact, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Saved {name} → {path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading MemeTrans dataset...")
    df = load_data()
    feature_cols = get_feature_cols(df)
    print(f"Dataset: {len(df)} samples, {len(feature_cols)} features\n")

    X = df[feature_cols].values.astype(np.float32)
    split = int(len(X) * 0.7)

    # ── Safety MLP: P(rug) ───────────────────────────────────────────────

    y_safety = np.where(df["label"] == "high", 1, 0).astype(np.float32)

    scaler_safety = StandardScaler()
    X_scaled = scaler_safety.fit_transform(X)
    X_train, X_test = X_scaled[:split], X_scaled[split:]
    y_train_s, y_test_s = y_safety[:split], y_safety[split:]

    safety_model, safety_auprc = train_mlp(
        X_train, y_train_s, X_test, y_test_s,
        model_name="Safety MLP (rug detection)",
        epochs=50,
    )
    save_mlp_artifact("safety_mlp", safety_model, scaler_safety, feature_cols, safety_auprc)

    # ── Pump MLP: P(50%+ return) ─────────────────────────────────────────

    y_pump = np.where(df["return_ratio"] > PUMP_THRESHOLD, 1, 0).astype(np.float32)

    scaler_pump = StandardScaler()
    X_scaled_p = scaler_pump.fit_transform(X)
    X_train_p, X_test_p = X_scaled_p[:split], X_scaled_p[split:]
    y_train_p, y_test_p = y_pump[:split], y_pump[split:]

    pump_model, pump_auprc = train_mlp(
        X_train_p, y_train_p, X_test_p, y_test_p,
        model_name="Pump MLP (50%+ return)",
        epochs=50,
    )
    save_mlp_artifact("pump_mlp", pump_model, scaler_pump, feature_cols, pump_auprc)

    print("\nDone. MLP models saved to models/")


if __name__ == "__main__":
    main()
