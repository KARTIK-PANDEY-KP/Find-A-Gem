"""Train MemeTrans-based models for safety and pump prediction.

Model A (Safety): Predicts P(high-risk / rug)
  - Binary: "high" = 1 (rug), "medium"/"low" = 0 (safe)
  - Output: P(rug) used as p_rug in scorer

Model B (Pump): Predicts P(50%+ return in ~1 hour)
  - Binary: return_ratio > 0.5 = 1 (pump), else 0
  - Output: P(pump) used as p_pump in scorer

Both models trained on the MemeTrans 122-feature dataset and saved
with their StandardScaler and feature column list.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
)
from sklearn.preprocessing import StandardScaler

DATASET_PATH = Path(__file__).resolve().parents[2] / "MemeTrans" / "data" / "feat_label.csv"
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "models"

RANDOM_SEED = 42
PUMP_THRESHOLD = 0.50


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATASET_PATH)
    df = df[(df["group3_time_span_valid"] >= 60) & (df["group3_holder_num"] >= 100)]
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    return df


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return sorted(c for c in df.columns if c.startswith("group"))


def train_safety_model(df: pd.DataFrame, feature_cols: list[str]):
    """Train Model A: P(rug/collapse). Label: high=1, else=0."""
    X = df[feature_cols].values.astype(np.float32)
    y = np.where(df["label"] == "high", 1, 0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    split = int(len(X_scaled) * 0.7)
    X_train, X_test = X_scaled[:split], X_scaled[split:]
    y_train, y_test = y[:split], y[split:]

    model = RandomForestClassifier(
        n_estimators=800,
        max_depth=16,
        min_samples_leaf=3,
        min_samples_split=6,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_SEED,
        max_features="sqrt",
    )
    model.fit(X_train, y_train)

    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    auprc = average_precision_score(y_test, y_proba)
    print("=" * 50)
    print("MODEL A: Safety (Rug Detection)")
    print(f"AUPRC: {auprc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["safe", "rug"], digits=4))

    return model, scaler, auprc


def train_pump_model(df: pd.DataFrame, feature_cols: list[str]):
    """Train Model B: P(50%+ pump). Label: return_ratio > threshold = 1."""
    X = df[feature_cols].values.astype(np.float32)
    y = np.where(df["return_ratio"] > PUMP_THRESHOLD, 1, 0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    split = int(len(X_scaled) * 0.7)
    X_train, X_test = X_scaled[:split], X_scaled[split:]
    y_train, y_test = y[:split], y[split:]

    pos_count = y_train.sum()
    neg_count = len(y_train) - pos_count
    print(f"\nPump labels — positive: {pos_count}, negative: {neg_count}")

    model = RandomForestClassifier(
        n_estimators=800,
        max_depth=16,
        min_samples_leaf=3,
        min_samples_split=6,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_SEED,
        max_features="sqrt",
    )
    model.fit(X_train, y_train)

    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    auprc = average_precision_score(y_test, y_proba)
    print("=" * 50)
    print("MODEL B: Pump Prediction (50%+ return)")
    print(f"AUPRC: {auprc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["no_pump", "pump"], digits=4))

    return model, scaler, auprc


def save_artifact(name: str, model, scaler, feature_cols: list[str], auprc: float):
    artifact = {
        "model": model,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "auprc": auprc,
    }
    path = OUTPUT_DIR / f"{name}.pkl"
    with open(path, "wb") as f:
        pickle.dump(artifact, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {name} → {path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading MemeTrans dataset...")
    df = load_data()
    feature_cols = get_feature_cols(df)
    print(f"Dataset: {len(df)} samples, {len(feature_cols)} features\n")

    safety_model, safety_scaler, safety_auprc = train_safety_model(df, feature_cols)
    pump_model, pump_scaler, pump_auprc = train_pump_model(df, feature_cols)

    save_artifact("safety_model", safety_model, safety_scaler, feature_cols, safety_auprc)
    save_artifact("pump_model", pump_model, pump_scaler, feature_cols, pump_auprc)

    with open(OUTPUT_DIR / "feature_cols.pkl", "wb") as f:
        pickle.dump(feature_cols, f)
    print(f"\nSaved feature column list ({len(feature_cols)} features)")
    print("Done.")


if __name__ == "__main__":
    main()
