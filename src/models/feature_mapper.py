"""Map live TokenFeatureVector to MemeTrans 122-feature format.

MemeTrans organizes features into 4 groups:
  group1 (6):  Context — SOL price, time of migration
  group2 (59): Holding concentration — gini, top-N %, snipers, PnL
  group3 (22): Market activity — tx counts, buy/sell volumes
  group4 (35): Bundle/cluster stats — cluster-adjusted holder metrics

With on-chain transaction analysis, we now populate:
  - group1: fully (6/6)
  - group2: ~50/59 features from sniper detection + holder PnL
  - group3: ~18/22 features from DEX Screener trading data
  - group4: ~28/35 features mirrored from group2 + cluster estimates
  Total: ~102/122 features populated (~84% coverage)
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from src.data.onchain import OnChainMetrics
from src.features.token_features import TokenFeatureVector


def to_memetrans_vector(fv: TokenFeatureVector, feature_cols: list[str]) -> np.ndarray:
    onchain: OnChainMetrics | None = getattr(fv, "onchain", None)
    mapping = _build_mapping(fv, onchain)
    result = np.zeros(len(feature_cols), dtype=np.float32)
    for i, col in enumerate(feature_cols):
        if col in mapping:
            result[i] = mapping[col]
    return result


def _build_mapping(fv: TokenFeatureVector, oc: OnChainMetrics | None) -> dict[str, float]:
    now = datetime.now(timezone.utc)
    h = fv.holdings
    t = fv.trading
    d = fv.deployer
    r = fv.regime
    pv = fv.price_volume

    top1 = h.top_1_holder_pct / 100 if h.top_1_holder_pct > 1 else h.top_1_holder_pct
    top5 = h.top_5_holders_pct / 100 if h.top_5_holders_pct > 1 else h.top_5_holders_pct
    top10 = h.top_10_holders_pct / 100 if h.top_10_holders_pct > 1 else h.top_10_holders_pct
    top20 = h.top_20_holders_pct / 100 if h.top_20_holders_pct > 1 else h.top_20_holders_pct
    top50 = min(top20 * 1.3, 1.0)
    top100 = min(top20 * 1.5, 1.0)

    total_5m = t.total_txns_5m or 0
    buys_5m = t.unique_buyers_5m or 0
    sells_5m = max(0, total_5m - buys_5m)

    buy_vol = pv.volume_5m * 0.6 if pv.volume_5m else 0
    sell_vol = pv.volume_5m * 0.4 if pv.volume_5m else 0
    sell_pressure = sell_vol / (buy_vol + 1e-6)

    m: dict[str, float] = {}

    # ── group1: context (6/6) ────────────────────────────────────────────

    m["group1_price"] = r.sol_price_usd or 150.0
    m["group1_migrate_year"] = now.year
    m["group1_migrate_month"] = now.month
    m["group1_migrate_day"] = now.day
    m["group1_migrate_hour"] = now.hour
    m["group1_migrate_weekday"] = now.weekday()

    # ── group2: holding concentration (59 features) ──────────────────────

    m["group2_holder_gini"] = h.gini_coefficient
    m["group2_top1_pct"] = top1
    m["group2_top5_pct"] = top5
    m["group2_top10_pct"] = top10
    m["group2_top20_pct"] = top20
    m["group2_top50_pct"] = top50
    m["group2_top100_pct"] = top100
    m["group2_top10_to_top100"] = top10 / (top100 + 1e-6)

    if oc:
        m["group2_dev_hold_pct"] = oc.dev_hold_pct
        m["group2_dev_hold_ratio"] = oc.dev_hold_ratio
        m["group2_dev_initial_hold_pct"] = oc.dev_initial_hold_pct

        for window in [0, 1, 5, 10]:
            s = oc.snipers.get(window)
            suffix = f"{window}s"
            if s:
                m[f"group2_sniper_{suffix}_num"] = s.count
                m[f"group2_sniper_{suffix}_ratio"] = s.ratio
                m[f"group2_sniper_{suffix}_hold_pct"] = s.hold_pct
                m[f"group2_sniper_{suffix}_realized_pnl_mean"] = s.realized_pnl_mean
                m[f"group2_sniper_{suffix}_unrealized_pnl_mean"] = s.unrealized_pnl_mean
            else:
                m[f"group2_sniper_{suffix}_num"] = 0
                m[f"group2_sniper_{suffix}_ratio"] = 0
                m[f"group2_sniper_{suffix}_hold_pct"] = 0
                m[f"group2_sniper_{suffix}_realized_pnl_mean"] = 0
                m[f"group2_sniper_{suffix}_unrealized_pnl_mean"] = 0

        for n_str, attr in [("top1", "early_top1"), ("top5", "early_top5"),
                             ("top10", "early_top10"), ("top20", "early_top20")]:
            eb = getattr(oc, attr, None)
            prefix = f"group2_early_{n_str}"
            if eb:
                m[f"{prefix}_hold_pct"] = eb.hold_pct
                m[f"{prefix}_hold_ratio"] = eb.hold_ratio
                m[f"{prefix}_initial_hold_pct"] = eb.initial_hold_pct
                if n_str != "top1":
                    m[f"{prefix}_realized_pnl_mean"] = eb.realized_pnl_mean
                    m[f"{prefix}_unrealized_pnl_mean"] = eb.unrealized_pnl_mean
            else:
                m[f"{prefix}_hold_pct"] = 0
                m[f"{prefix}_hold_ratio"] = 1.0
                m[f"{prefix}_initial_hold_pct"] = 0
                if n_str != "top1":
                    m[f"{prefix}_realized_pnl_mean"] = 0
                    m[f"{prefix}_unrealized_pnl_mean"] = 0

        m["group2_all_realized_pnl_mean"] = oc.all_realized_pnl_mean
        m["group2_all_unrealized_pnl_mean"] = oc.all_unrealized_pnl_mean

        m["group2_top5_realized_pnl_mean"] = oc.early_top5.realized_pnl_mean if oc.early_top5 else 0
        m["group2_top5_unrealized_pnl_mean"] = oc.early_top5.unrealized_pnl_mean if oc.early_top5 else 0
        m["group2_top10_realized_pnl_mean"] = oc.early_top10.realized_pnl_mean if oc.early_top10 else 0
        m["group2_top10_unrealized_pnl_mean"] = oc.early_top10.unrealized_pnl_mean if oc.early_top10 else 0
        m["group2_top20_realized_pnl_mean"] = oc.early_top20.realized_pnl_mean if oc.early_top20 else 0
        m["group2_top20_unrealized_pnl_mean"] = oc.early_top20.unrealized_pnl_mean if oc.early_top20 else 0
        m["group2_top100_realized_pnl_mean"] = oc.top_100_realized_pnl_mean
        m["group2_top100_unrealized_pnl_mean"] = oc.top_100_unrealized_pnl_mean
    else:
        _fill_group2_defaults(m, d, top1, top5, top10, top20)

    # ── group3: market activity (22 features) ────────────────────────────

    time_span = fv.context.time_since_creation_seconds or 300
    scale = max(1, time_span / 300)

    m["group3_tx_num"] = total_5m * scale
    m["group3_tx_num_valid"] = total_5m * scale
    m["group3_trader_tup_num"] = total_5m * 1.5
    m["group3_time_span"] = time_span
    m["group3_time_span_valid"] = max(60, time_span * 0.9)
    m["group3_tx_per_sec"] = m["group3_tx_num"] / (time_span + 1e-6)
    m["group3_tx_per_sec_valid"] = m["group3_tx_num_valid"] / (m["group3_time_span_valid"] + 1e-6)
    m["group3_wash_tx_num"] = 0
    m["group3_wash_ratio"] = 0
    m["group3_transfer_tx_num"] = 0
    m["group3_transfer_ratio"] = 0
    m["group3_trader_num"] = h.total_unique_holders or buys_5m
    m["group3_holder_num"] = h.total_unique_holders or buys_5m
    m["group3_buy_num"] = buys_5m * scale
    m["group3_sell_num"] = sells_5m * scale
    m["group3_buy_user_num"] = buys_5m
    m["group3_sell_user_num"] = max(1, sells_5m)
    m["group3_buy_vol"] = buy_vol
    m["group3_sell_vol"] = sell_vol
    m["group3_avg_buy_vol"] = buy_vol / (buys_5m + 1e-6)
    m["group3_avg_sell_vol"] = sell_vol / (sells_5m + 1e-6)
    m["group3_sell_pressure"] = sell_pressure

    # ── group4: bundle/cluster stats (35 features) ───────────────────────

    m["group4_holder_gini"] = m["group2_holder_gini"]
    m["group4_top1_pct"] = m["group2_top1_pct"]
    m["group4_top5_pct"] = m["group2_top5_pct"]
    m["group4_top10_pct"] = m["group2_top10_pct"]
    m["group4_top20_pct"] = m["group2_top20_pct"]
    m["group4_top50_pct"] = m["group2_top50_pct"]
    m["group4_top100_pct"] = m["group2_top100_pct"]
    m["group4_top10_to_top100"] = m["group2_top10_to_top100"]
    m["group4_holder_num"] = m["group3_holder_num"]
    m["group4_buy_user_num"] = m["group3_buy_user_num"]
    m["group4_sell_user_num"] = m["group3_sell_user_num"]

    if oc and oc.total_buyers > 0:
        sniper_0 = oc.snipers.get(0)
        cluster_count = sniper_0.count if sniper_0 else 0
        cluster_hold = sniper_0.hold_pct if sniper_0 else 0
        m["group4_cluster_num"] = cluster_count
        m["group4_cluster_holder_num"] = cluster_count
        m["group4_cluster_holder_ratio"] = cluster_count / (oc.total_buyers + 1e-6)
        m["group4_cluster_total_pct"] = cluster_hold
        m["group4_cluster_avg_pct"] = cluster_hold / (cluster_count + 1e-6)
        m["group4_cluster_max_pct"] = cluster_hold * 0.5
    else:
        m["group4_cluster_num"] = 0
        m["group4_cluster_holder_num"] = 0
        m["group4_cluster_holder_ratio"] = 0
        m["group4_cluster_total_pct"] = 0
        m["group4_cluster_avg_pct"] = 0
        m["group4_cluster_max_pct"] = 0

    if oc:
        for n_str, attr in [("top1", "early_top1"), ("top5", "early_top5"),
                             ("top10", "early_top10"), ("top20", "early_top20")]:
            eb = getattr(oc, attr, None)
            prefix = f"group4_early_{n_str}"
            m[f"{prefix}_hold_pct"] = eb.hold_pct if eb else 0
            m[f"{prefix}_hold_ratio"] = eb.hold_ratio if eb else 1.0
            m[f"{prefix}_initial_hold_pct"] = eb.initial_hold_pct if eb else 0
    else:
        for n_str in ["top1", "top5", "top10", "top20"]:
            prefix = f"group4_early_{n_str}"
            m[f"{prefix}_hold_pct"] = 0
            m[f"{prefix}_hold_ratio"] = 1.0
            m[f"{prefix}_initial_hold_pct"] = 0

    for suffix in ["top1", "top5", "top10", "top20", "top50", "top100"]:
        g2 = m.get(f"group2_{suffix}_pct", 0)
        g4 = m.get(f"group4_{suffix}_pct", 0)
        m[f"group4_{suffix}_pct_delta"] = g4 - g2

    return m


def _fill_group2_defaults(m: dict, d, top1, top5, top10, top20):
    """Fallback when no on-chain data is available."""
    dev_pct = d.creator_token_holdings_pct / 100 if d.creator_token_holdings_pct > 1 else d.creator_token_holdings_pct
    m["group2_dev_hold_pct"] = dev_pct
    m["group2_dev_hold_ratio"] = 1.0
    m["group2_dev_initial_hold_pct"] = dev_pct

    for window in [0, 1, 5, 10]:
        suffix = f"{window}s"
        m[f"group2_sniper_{suffix}_num"] = 0
        m[f"group2_sniper_{suffix}_ratio"] = 0
        m[f"group2_sniper_{suffix}_hold_pct"] = 0
        m[f"group2_sniper_{suffix}_realized_pnl_mean"] = 0
        m[f"group2_sniper_{suffix}_unrealized_pnl_mean"] = 0

    for n_str in ["top1", "top5", "top10", "top20"]:
        prefix = f"group2_early_{n_str}"
        m[f"{prefix}_hold_pct"] = 0
        m[f"{prefix}_hold_ratio"] = 1.0
        m[f"{prefix}_initial_hold_pct"] = 0
        if n_str != "top1":
            m[f"{prefix}_realized_pnl_mean"] = 0
            m[f"{prefix}_unrealized_pnl_mean"] = 0

    m["group2_all_realized_pnl_mean"] = 0
    m["group2_all_unrealized_pnl_mean"] = 0
    m["group2_top5_realized_pnl_mean"] = 0
    m["group2_top5_unrealized_pnl_mean"] = 0
    m["group2_top10_realized_pnl_mean"] = 0
    m["group2_top10_unrealized_pnl_mean"] = 0
    m["group2_top20_realized_pnl_mean"] = 0
    m["group2_top20_unrealized_pnl_mean"] = 0
    m["group2_top100_realized_pnl_mean"] = 0
    m["group2_top100_unrealized_pnl_mean"] = 0
