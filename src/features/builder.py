"""Feature builder — assembles TokenFeatureVector from live API data.

Orchestrates calls to Helius, RugCheck, DEX Screener, and on-chain analysis
to populate all feature groups including sniper/PnL/early buyer data.
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone

import structlog

from src.data.discovery import BirdeyeDiscovery, TokenLaunch
from src.data.helius import HeliusClient, TokenHolderInfo
from src.data.onchain import OnChainAnalyzer, OnChainMetrics
from src.data.security import (
    BirdeyeSecurityScanner,
    RugCheckScanner,
    SecurityReport,
)
from src.features.token_features import (
    BundleSniperFeatures,
    ContextFeatures,
    DeployerFeatures,
    HoldingFeatures,
    LiquidityFeatures,
    ManipulationFeatures,
    MarketRegimeFeatures,
    PriceVolumeFeatures,
    SecurityFeatures,
    TokenFeatureVector,
    TradingActivityFeatures,
    compute_gini,
    compute_hhi,
)

log = structlog.get_logger()

_REGIME_CACHE_TTL = 300


class FeatureBuilder:
    def __init__(
        self,
        helius: HeliusClient,
        birdeye: BirdeyeDiscovery,
        rugcheck: RugCheckScanner,
        birdeye_security: BirdeyeSecurityScanner,
    ):
        self._helius = helius
        self._birdeye = birdeye
        self._rugcheck = rugcheck
        self._birdeye_security = birdeye_security
        self._onchain = OnChainAnalyzer(helius)
        self._regime_cache: MarketRegimeFeatures | None = None
        self._regime_fetched_at: float = 0

    async def build(self, launch: TokenLaunch) -> TokenFeatureVector:
        mint = launch.mint_address

        security_task = self._rugcheck.scan_token(mint)
        holders_task = self._helius.get_token_largest_accounts(mint)
        deployer_task = (
            self._helius.get_deployer_profile(launch.deployer)
            if launch.deployer else _noop()
        )

        results = await asyncio.gather(
            security_task, holders_task, deployer_task,
            return_exceptions=True,
        )

        rc_raw = _safe_result(results[0])
        security_report = self._rugcheck.parse_report(rc_raw) if rc_raw else None
        holders: list[TokenHolderInfo] = _safe_result(results[1]) or []
        deployer_profile = _safe_result(results[2]) if launch.deployer else None

        creation_ts = int(launch.created_at.timestamp()) if launch.created_at else 0
        current_price = launch.price_usd or 0

        try:
            onchain = await self._onchain.analyze(
                mint=mint,
                creation_ts=creation_ts,
                current_price=current_price,
                holders=holders,
                deployer=launch.deployer,
                tx_limit=80,
            )
        except Exception:
            log.warning("onchain_analysis_failed", mint=mint[:16])
            onchain = OnChainMetrics()

        context = self._build_context(launch)
        deployer_feats = self._build_deployer(deployer_profile, onchain)
        security_feats = self._build_security(security_report)
        holding_feats = self._build_holdings(holders)
        bundle_feats = self._build_bundles(onchain)
        price_vol = self._build_price_volume_from_launch(launch)
        trading = self._build_trading_from_launch(launch)
        liquidity = self._build_liquidity_from_launch(launch)
        regime = await self._build_regime()

        fv = TokenFeatureVector(
            mint_address=mint,
            context=context,
            deployer=deployer_feats,
            security=security_feats,
            holdings=holding_feats,
            bundles=bundle_feats,
            trading=trading,
            price_volume=price_vol,
            liquidity=liquidity,
            manipulation=ManipulationFeatures(),
            regime=regime,
        )
        fv.onchain = onchain
        return fv

    def _build_context(self, launch: TokenLaunch) -> ContextFeatures:
        now = datetime.now(timezone.utc)
        age_seconds = (now - launch.created_at).total_seconds() if launch.created_at else 0
        return ContextFeatures(
            launch_platform=launch.platform.value,
            time_since_creation_seconds=max(0, age_seconds),
            migration_status=launch.phase.value,
        )

    def _build_deployer(self, profile, onchain: OnChainMetrics) -> DeployerFeatures:
        feats = DeployerFeatures()
        if profile:
            feats.prior_token_count = profile.prior_token_count
            feats.deployer_sol_balance = profile.sol_balance
        feats.creator_token_holdings_pct = onchain.dev_hold_pct * 100
        return feats

    def _build_security(self, report: SecurityReport | None) -> SecurityFeatures:
        if report is None:
            return SecurityFeatures()
        return SecurityFeatures(
            mint_authority_active=report.mint_authority_active or report.is_mintable,
            freeze_authority_active=report.freeze_authority_active,
            ownership_renounced=report.ownership_renounced,
            is_honeypot=report.is_honeypot,
            mutable_metadata=report.mutable_metadata,
            on_jupiter_strict=report.on_jupiter_strict,
            rugcheck_score=report.rugcheck_score or 0.0,
            birdeye_security_score=report.risk_score,
        )

    def _build_holdings(self, holders: list[TokenHolderInfo]) -> HoldingFeatures:
        if not holders:
            return HoldingFeatures()
        pcts = [h.pct_of_supply for h in holders]
        amounts = [h.amount for h in holders]
        return HoldingFeatures(
            top_1_holder_pct=pcts[0] if len(pcts) >= 1 else 0,
            top_5_holders_pct=sum(pcts[:5]),
            top_10_holders_pct=sum(pcts[:10]),
            top_20_holders_pct=sum(pcts[:20]),
            gini_coefficient=compute_gini(amounts),
            hhi_index=compute_hhi(amounts),
            total_unique_holders=len(holders),
        )

    def _build_bundles(self, onchain: OnChainMetrics) -> BundleSniperFeatures:
        sniper_0s = onchain.snipers.get(0)
        return BundleSniperFeatures(
            same_block_sniper_count=sniper_0s.count if sniper_0s else 0,
            bundled_supply_pct=sniper_0s.hold_pct * 100 if sniper_0s else 0,
        )

    def _build_price_volume_from_launch(self, launch: TokenLaunch) -> PriceVolumeFeatures:
        volume_change_rate = 0.0
        if launch.volume_1h and launch.volume_6h:
            hourly_avg = launch.volume_6h / 6
            volume_change_rate = launch.volume_1h / hourly_avg if hourly_avg > 0 else 0

        return PriceVolumeFeatures(
            price_change_5m=launch.price_change_5m,
            price_change_1h=launch.price_change_1h,
            price_change_15m=launch.price_change_1h / 4 if launch.price_change_1h else 0,
            volume_5m=launch.volume_5m,
            volume_1m=launch.volume_5m / 5 if launch.volume_5m else 0,
            volume_3m=launch.volume_5m * 0.6 if launch.volume_5m else 0,
            price_velocity=launch.price_change_5m,
            price_acceleration=launch.price_change_5m - (launch.price_change_1h / 12),
            volume_change_rate=volume_change_rate,
        )

    def _build_trading_from_launch(self, launch: TokenLaunch) -> TradingActivityFeatures:
        total_5m = launch.buys_5m + launch.sells_5m
        total_1h = launch.buys_1h + launch.sells_1h
        buy_sell_count_ratio = launch.buys_5m / launch.sells_5m if launch.sells_5m > 0 else 0
        tx_accel = 0.0
        if total_1h > 0:
            rate_5m = total_5m / 5
            rate_1h = total_1h / 60
            tx_accel = rate_5m - rate_1h if rate_1h > 0 else 0

        return TradingActivityFeatures(
            total_txns_5m=total_5m,
            unique_buyers_5m=launch.buys_5m,
            unique_buyers_1m=launch.buys_5m // 5 if launch.buys_5m else 0,
            buy_sell_count_ratio=buy_sell_count_ratio,
            buy_sell_volume_ratio=buy_sell_count_ratio,
            avg_buy_size_sol=launch.volume_5m / launch.buys_5m / 150 if launch.buys_5m else 0,
            tx_count_acceleration=tx_accel,
            new_buyer_rate=launch.buys_5m / 5 if launch.buys_5m else 0,
        )

    def _build_liquidity_from_launch(self, launch: TokenLaunch) -> LiquidityFeatures:
        liq = launch.liquidity_usd or 0
        mcap = launch.market_cap_usd or 0
        sol_price = 150.0
        return LiquidityFeatures(
            total_liquidity_sol=liq / sol_price if liq else 0,
            mcap_liquidity_ratio=mcap / liq if liq > 0 else 0,
            fdv_usd=mcap,
        )

    async def _build_regime(self) -> MarketRegimeFeatures:
        now = time.monotonic()
        if self._regime_cache and (now - self._regime_fetched_at) < _REGIME_CACHE_TTL:
            return self._regime_cache

        sol_overview = await self._birdeye.get_token_overview(
            "So11111111111111111111111111111111111111112"
        )
        if sol_overview is None:
            return self._regime_cache or MarketRegimeFeatures()

        regime = MarketRegimeFeatures(
            sol_price_usd=sol_overview.get("price", 0) or 0,
            sol_price_change_1h=sol_overview.get("priceChange1hPercent", 0) or 0,
            sol_price_change_24h=sol_overview.get("priceChange24hPercent", 0) or 0,
        )
        self._regime_cache = regime
        self._regime_fetched_at = now
        return regime


async def _noop():
    return None


def _safe_result(result):
    if isinstance(result, BaseException):
        log.warning("feature_fetch_error", error=str(result))
        return None
    return result
