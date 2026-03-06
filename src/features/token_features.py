"""Feature engineering for Solana memecoin prediction.

Implements the ~80 feature masterlist from the research compendium, organized
into feature groups matching the MemeTrans paper's taxonomy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ContextFeatures:
    """Launch metadata and environment."""

    launch_platform: str = ""
    bonding_curve_tier: int = 0
    sale_duration_seconds: float = 0.0
    time_since_creation_seconds: float = 0.0
    migration_status: str = ""
    has_website: bool = False
    has_social: bool = False


@dataclass
class DeployerFeatures:
    """Deployer / creator wallet history."""

    prior_token_count: int = 0
    prior_token_death_rate: float = 0.0
    avg_token_lifespan_hours: float = 0.0
    deployer_sol_balance: float = 0.0
    deployer_account_age_days: float = 0.0
    has_sniper_funding_link: bool = False
    creator_token_holdings_pct: float = 0.0


@dataclass
class SecurityFeatures:
    """Token security characteristics from RugCheck/Birdeye."""

    mint_authority_active: bool = False
    freeze_authority_active: bool = False
    ownership_renounced: bool = True
    is_honeypot: bool = False
    has_transfer_fee: bool = False
    max_transfer_fee_pct: float = 0.0
    mutable_metadata: bool = False
    on_jupiter_strict: bool = False
    rugcheck_score: float = 0.0
    birdeye_security_score: float = 0.0


@dataclass
class HoldingFeatures:
    """Token holder distribution metrics."""

    top_1_holder_pct: float = 0.0
    top_5_holders_pct: float = 0.0
    top_10_holders_pct: float = 0.0
    top_20_holders_pct: float = 0.0
    gini_coefficient: float = 0.0
    hhi_index: float = 0.0
    total_unique_holders: int = 0
    holder_growth_1m: float = 0.0
    holder_growth_5m: float = 0.0
    holder_growth_15m: float = 0.0
    fresh_wallet_holder_pct: float = 0.0
    airdrop_recipient_pct: float = 0.0


@dataclass
class BundleSniperFeatures:
    """Bundle and sniper detection metrics."""

    bundle_tx_count: int = 0
    bundled_supply_pct: float = 0.0
    same_block_sniper_count: int = 0
    sniper_deployer_funding_link: bool = False
    sniper_median_exit_seconds: float = 0.0
    bundled_account_count: int = 0


@dataclass
class TradingActivityFeatures:
    """First-minutes trading pattern features."""

    total_txns_1m: int = 0
    total_txns_3m: int = 0
    total_txns_5m: int = 0
    unique_buyers_1m: int = 0
    unique_buyers_3m: int = 0
    unique_buyers_5m: int = 0
    buy_sell_count_ratio: float = 0.0
    buy_sell_volume_ratio: float = 0.0
    avg_buy_size_sol: float = 0.0
    max_single_buy_sol: float = 0.0
    tx_count_acceleration: float = 0.0
    new_buyer_rate: float = 0.0
    repeat_buyer_ratio: float = 0.0
    median_time_between_trades_s: float = 0.0


@dataclass
class PriceVolumeFeatures:
    """Price and volume time-series features."""

    price_change_1m: float = 0.0
    price_change_3m: float = 0.0
    price_change_5m: float = 0.0
    price_change_15m: float = 0.0
    price_change_1h: float = 0.0
    price_velocity: float = 0.0
    price_acceleration: float = 0.0
    volume_1m: float = 0.0
    volume_3m: float = 0.0
    volume_5m: float = 0.0
    volume_change_rate: float = 0.0
    vwap_deviation: float = 0.0
    rsi: float = 50.0
    price_volume_correlation: float = 0.0
    volatility: float = 0.0
    max_drawdown_from_ath: float = 0.0


@dataclass
class LiquidityFeatures:
    """Liquidity pool health features."""

    total_liquidity_sol: float = 0.0
    liquidity_growth_rate: float = 0.0
    liquidity_burned_pct: float = 0.0
    liquidity_locked_pct: float = 0.0
    lp_holder_count: int = 0
    slippage_at_100: float = 0.0
    slippage_at_500: float = 0.0
    slippage_at_1000: float = 0.0
    mcap_liquidity_ratio: float = 0.0
    fdv_usd: float = 0.0


@dataclass
class ManipulationFeatures:
    """Manipulation detection indicators."""

    wash_trading_score: float = 0.0
    circular_volume_pct: float = 0.0
    lpi_indicator: float = 0.0
    coordinated_network_score: float = 0.0
    volume_spike_no_price: bool = False
    price_spike_no_volume: bool = False


@dataclass
class MarketRegimeFeatures:
    """Broader market context."""

    sol_price_usd: float = 0.0
    sol_price_change_1h: float = 0.0
    sol_price_change_4h: float = 0.0
    sol_price_change_24h: float = 0.0
    new_token_launch_rate_1h: int = 0
    avg_memecoin_lifespan_24h: float = 0.0
    priority_fee_level: float = 0.0


@dataclass
class TokenFeatureVector:
    """Complete feature vector for a single token, combining all feature groups."""

    mint_address: str
    context: ContextFeatures = field(default_factory=ContextFeatures)
    deployer: DeployerFeatures = field(default_factory=DeployerFeatures)
    security: SecurityFeatures = field(default_factory=SecurityFeatures)
    holdings: HoldingFeatures = field(default_factory=HoldingFeatures)
    bundles: BundleSniperFeatures = field(default_factory=BundleSniperFeatures)
    trading: TradingActivityFeatures = field(default_factory=TradingActivityFeatures)
    price_volume: PriceVolumeFeatures = field(default_factory=PriceVolumeFeatures)
    liquidity: LiquidityFeatures = field(default_factory=LiquidityFeatures)
    manipulation: ManipulationFeatures = field(default_factory=ManipulationFeatures)
    regime: MarketRegimeFeatures = field(default_factory=MarketRegimeFeatures)

    def to_flat_dict(self) -> dict[str, float | int | bool | str]:
        """Flatten all feature groups into a single dict for model input."""
        flat: dict[str, float | int | bool | str] = {"mint_address": self.mint_address}
        for group_name in [
            "context", "deployer", "security", "holdings", "bundles",
            "trading", "price_volume", "liquidity", "manipulation", "regime",
        ]:
            group = getattr(self, group_name)
            for fname, fval in group.__dict__.items():
                flat[f"{group_name}__{fname}"] = fval
        return flat

    def to_numeric_array(self) -> np.ndarray:
        """Convert numeric features to numpy array for model input."""
        flat = self.to_flat_dict()
        numeric_vals = []
        for k, v in flat.items():
            if k == "mint_address":
                continue
            if isinstance(v, bool):
                numeric_vals.append(float(v))
            elif isinstance(v, (int, float)):
                numeric_vals.append(float(v))
        return np.array(numeric_vals, dtype=np.float32)


def compute_gini(holdings: list[float]) -> float:
    """Compute Gini coefficient from a list of holder balances."""
    if not holdings or sum(holdings) == 0:
        return 0.0
    arr = np.sort(np.array(holdings, dtype=np.float64))
    n = len(arr)
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * arr) - (n + 1) * np.sum(arr)) / (n * np.sum(arr)))


def compute_hhi(holdings: list[float]) -> float:
    """Compute Herfindahl-Hirschman Index from holder balances."""
    if not holdings or sum(holdings) == 0:
        return 0.0
    total = sum(holdings)
    shares = [h / total for h in holdings]
    return sum(s * s for s in shares)


def compute_rsi(prices: list[float], period: int = 14) -> float:
    """Compute RSI from a price series."""
    if len(prices) < period + 1:
        return 50.0
    deltas = np.diff(prices)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    avg_gain = np.mean(gains[-period:])
    avg_loss = np.mean(losses[-period:])
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return float(100 - (100 / (1 + rs)))
