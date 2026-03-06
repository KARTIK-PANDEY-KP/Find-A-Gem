"""Three-model scoring system for Solana memecoin prediction.

Model A: Rug / collapse probability
  - RF (MemeTrans, AUPRC ~0.93) + MLP (MemeTrans, AUPRC ~TBD)
  - Ensemble: weighted average of RF and MLP predictions

Model B: Pump probability — P(50%+ return in ~1 hour)
  - RF + MLP ensemble

Model C: Execution feasibility (heuristic)

When MLP models are available, predictions are ensembled with RF using
a weighted average (MLP 0.4, RF 0.6). Falls back to RF-only or heuristics.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import structlog
import torch
import torch.nn as nn

from src.features.token_features import TokenFeatureVector
from src.models.feature_mapper import to_memetrans_vector

log = structlog.get_logger()

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"

RF_WEIGHT = 0.55
MLP_WEIGHT = 0.45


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


@dataclass
class PredictionResult:
    mint_address: str
    p_rug: float
    p_pump: float
    exec_quality: float
    regime_mult: float

    @property
    def p_survive(self) -> float:
        return 1.0 - self.p_rug

    @property
    def composite_score(self) -> float:
        return self.p_pump * self.p_survive * self.exec_quality * self.regime_mult

    @property
    def risk_adjusted_score(self) -> float:
        if self.p_rug > 0.95:
            return 0.0
        survival_weight = self.p_survive ** 2
        return self.p_pump * survival_weight * self.exec_quality * self.regime_mult


def _load_artifact(name: str) -> dict | None:
    path = MODELS_DIR / f"{name}.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        artifact = pickle.load(f)

    if "state_dict" in artifact:
        model = MLP(
            input_dim=artifact["input_dim"],
            hidden_dims=artifact.get("hidden_dims", [512, 256]),
            dropout=artifact.get("dropout", 0.2),
        )
        model.load_state_dict(artifact["state_dict"])
        model.eval()
        artifact["model"] = model

    return artifact


def _mlp_predict(model: MLP, scaler, feature_cols: list[str], fv: TokenFeatureVector) -> float:
    x = to_memetrans_vector(fv, feature_cols)
    x_scaled = scaler.transform(x.reshape(1, -1)).astype(np.float32)
    x_tensor = torch.from_numpy(x_scaled)
    with torch.no_grad():
        logit = model(x_tensor)
        prob = torch.sigmoid(logit).item()
    return prob


def _rf_predict(model, scaler, feature_cols: list[str], fv: TokenFeatureVector) -> float:
    x = to_memetrans_vector(fv, feature_cols)
    x_scaled = scaler.transform(x.reshape(1, -1))
    return float(model.predict_proba(x_scaled)[0, 1])


class SafetyFilter:
    """Model A: Predicts P(rug/collapse). Ensemble of RF + MLP."""

    def __init__(self):
        self._rf = _load_artifact("safety_model")
        self._mlp = _load_artifact("safety_mlp")

        if self._rf:
            log.info("safety_rf_loaded", auprc=self._rf.get("auprc"))
        if self._mlp:
            log.info("safety_mlp_loaded", auprc=self._mlp.get("auprc"))
        if not self._rf and not self._mlp:
            log.warning("no_safety_models_found")

    def predict(self, features: dict, feature_vector: TokenFeatureVector | None = None) -> tuple[float, list[str]]:
        reasons: list[str] = []

        if features.get("security__is_honeypot"):
            return 1.0, ["honeypot detected"]

        hard_score = 0.0
        if features.get("security__mint_authority_active"):
            hard_score += 0.3
            reasons.append("mint authority active")
        if features.get("security__freeze_authority_active"):
            hard_score += 0.3
            reasons.append("freeze authority active")

        if feature_vector is not None and (self._rf or self._mlp):
            predictions = []
            weights = []

            if self._rf:
                rf_p = _rf_predict(
                    self._rf["model"], self._rf["scaler"],
                    self._rf["feature_cols"], feature_vector,
                )
                predictions.append(rf_p)
                weights.append(RF_WEIGHT)

            if self._mlp:
                mlp_p = _mlp_predict(
                    self._mlp["model"], self._mlp["scaler"],
                    self._mlp["feature_cols"], feature_vector,
                )
                predictions.append(mlp_p)
                weights.append(MLP_WEIGHT)

            total_w = sum(weights)
            ensemble_p = sum(p * w for p, w in zip(predictions, weights)) / total_w
            score = max(ensemble_p, hard_score)

            if ensemble_p > 0.7:
                reasons.append(f"ML ensemble: high rug risk ({ensemble_p:.0%})")
        else:
            score = self._heuristic(features, hard_score, reasons)

        return min(score, 1.0), reasons

    def _heuristic(self, features: dict, base_score: float, reasons: list[str]) -> float:
        score = base_score
        if not features.get("security__ownership_renounced", True):
            score += 0.1
            reasons.append("ownership not renounced")

        top10 = features.get("holdings__top_10_holders_pct", 0)
        if top10 > 80:
            score += 0.2
            reasons.append(f"extreme holder concentration: {top10:.0f}%")
        elif top10 > 50:
            score += 0.1
            reasons.append(f"high holder concentration: {top10:.0f}%")

        deployer_death_rate = features.get("deployer__prior_token_death_rate", 0)
        if deployer_death_rate > 0.8:
            score += 0.2
            reasons.append(f"serial rugger (death rate: {deployer_death_rate:.0%})")

        return score


class PumpPredictor:
    """Model B: Predicts P(50%+ return). Ensemble of RF + MLP."""

    def __init__(self):
        self._rf = _load_artifact("pump_model")
        self._mlp = _load_artifact("pump_mlp")

        if self._rf:
            log.info("pump_rf_loaded", auprc=self._rf.get("auprc"))
        if self._mlp:
            log.info("pump_mlp_loaded", auprc=self._mlp.get("auprc"))
        if not self._rf and not self._mlp:
            log.warning("no_pump_models_found")

    def predict(self, features: dict, feature_vector: TokenFeatureVector | None = None) -> float:
        if feature_vector is not None and (self._rf or self._mlp):
            predictions = []
            weights = []

            if self._rf:
                rf_p = _rf_predict(
                    self._rf["model"], self._rf["scaler"],
                    self._rf["feature_cols"], feature_vector,
                )
                predictions.append(rf_p)
                weights.append(RF_WEIGHT)

            if self._mlp:
                mlp_p = _mlp_predict(
                    self._mlp["model"], self._mlp["scaler"],
                    self._mlp["feature_cols"], feature_vector,
                )
                predictions.append(mlp_p)
                weights.append(MLP_WEIGHT)

            total_w = sum(weights)
            return sum(p * w for p, w in zip(predictions, weights)) / total_w

        return self._heuristic(features)

    def _heuristic(self, features: dict) -> float:
        score = 0.0

        buyer_growth = features.get("trading__unique_buyers_5m", 0)
        if buyer_growth > 50:
            score += 0.3
        elif buyer_growth > 20:
            score += 0.15

        buy_sell_ratio = features.get("trading__buy_sell_volume_ratio", 1.0)
        if buy_sell_ratio > 3.0:
            score += 0.2
        elif buy_sell_ratio > 1.5:
            score += 0.1

        price_vel = features.get("price_volume__price_velocity", 0)
        if price_vel > 0:
            score += min(0.2, price_vel / 100)

        vol_rate = features.get("price_volume__volume_change_rate", 0)
        if vol_rate > 2.0:
            score += 0.15

        tx_accel = features.get("trading__tx_count_acceleration", 0)
        if tx_accel > 0:
            score += min(0.15, tx_accel / 10)

        return min(score, 1.0)


class ExecutionAssessor:
    MIN_LIQUIDITY_SOL = 5.0
    MAX_SLIPPAGE_PCT = 10.0

    def assess(self, features: dict) -> float:
        liquidity = features.get("liquidity__total_liquidity_sol", 0)
        if liquidity < self.MIN_LIQUIDITY_SOL:
            return 0.0

        slippage = features.get("liquidity__slippage_at_500", 100)
        if slippage > self.MAX_SLIPPAGE_PCT:
            return 0.1

        liq_score = min(1.0, liquidity / 100)
        slippage_score = max(0, 1 - slippage / self.MAX_SLIPPAGE_PCT)
        return liq_score * 0.6 + slippage_score * 0.4


class RegimeDetector:
    def get_multiplier(self, features: dict) -> float:
        sol_change_1h = features.get("regime__sol_price_change_1h", 0)
        sol_change_24h = features.get("regime__sol_price_change_24h", 0)

        if sol_change_24h < -5:
            return 0.6
        elif sol_change_24h > 5:
            return 1.3
        elif sol_change_1h > 2:
            return 1.1
        elif sol_change_1h < -2:
            return 0.8
        return 1.0


class TokenScorer:
    def __init__(self):
        self.safety = SafetyFilter()
        self.pump = PumpPredictor()
        self.execution = ExecutionAssessor()
        self.regime = RegimeDetector()

    def score(self, features: dict, feature_vector: TokenFeatureVector | None = None) -> PredictionResult:
        p_rug, reasons = self.safety.predict(features, feature_vector)
        p_pump = self.pump.predict(features, feature_vector)
        exec_quality = self.execution.assess(features)
        regime_mult = self.regime.get_multiplier(features)

        return PredictionResult(
            mint_address=features.get("mint_address", ""),
            p_rug=p_rug,
            p_pump=p_pump,
            exec_quality=exec_quality,
            regime_mult=regime_mult,
        )
