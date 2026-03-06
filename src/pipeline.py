"""Main scanning pipeline: discover → enrich → score → rank.

Uses multiple discovery sources for broad market coverage:
  - DEX Screener: latest profiles, boosted, top boosted, keyword search
  - GeckoTerminal: trending pools, new pools, top pools on Solana
  - Token rotation: re-evaluates tokens after cooldown for fresh signals
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone

import httpx
import structlog

from src.data.discovery import (
    BirdeyeDiscovery,
    DexScreenerDiscovery,
    GeckoTerminalDiscovery,
    LaunchPhase,
    LaunchPlatform,
    TokenLaunch,
    TokenTracker,
)
from src.data.helius import HeliusClient
from src.data.security import BirdeyeSecurityScanner, RugCheckScanner
from src.features.builder import FeatureBuilder
from src.features.token_features import TokenFeatureVector
from src.models.scorer import PredictionResult, TokenScorer
from src.utils.config import Settings
from src.utils.rate_limit import RateLimiter, RetryClient

log = structlog.get_logger()

CONCURRENCY = 3

SEARCH_TERMS = [
    "solana meme", "pump", "doge", "pepe", "trump", "ai",
    "cat", "dog", "elon", "moon", "bonk", "wojak", "chad",
    "frog", "wen", "gm", "sol", "based", "sigma", "king",
]


@dataclass
class ScoredToken:
    launch: TokenLaunch
    features: TokenFeatureVector
    prediction: PredictionResult
    scored_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def score(self) -> float:
        return self.prediction.composite_score

    def summary(self) -> str:
        p = self.prediction
        risk_bar = _bar(p.p_rug, inverted=True)
        pump_bar = _bar(p.p_pump)
        exec_bar = _bar(p.exec_quality)
        return (
            f"{'─' * 60}\n"
            f"  {self.launch.name or self.launch.symbol or self.launch.mint_address[:12]}\n"
            f"  Mint: {self.launch.mint_address}\n"
            f"  Platform: {self.launch.platform.value}  |  Phase: {self.launch.phase.value}\n"
            f"  Price: ${self.launch.price_usd or 0:.8f}  |  "
            f"MCap: ${self.launch.market_cap_usd or 0:,.0f}  |  "
            f"Liq: ${self.launch.liquidity_usd or 0:,.0f}\n"
            f"\n"
            f"  Safety   {risk_bar} {p.p_survive:.0%} survive\n"
            f"  Pump     {pump_bar} {p.p_pump:.0%} chance\n"
            f"  Exec     {exec_bar} {p.exec_quality:.0%} quality\n"
            f"  Regime   {p.regime_mult:.2f}x\n"
            f"\n"
            f"  SCORE: {p.composite_score:.3f}  "
            f"(risk-adj: {p.risk_adjusted_score:.3f})\n"
            f"{'─' * 60}"
        )


def _bar(value: float, width: int = 20, inverted: bool = False) -> str:
    v = 1 - value if inverted else value
    filled = int(v * width)
    return f"[{'█' * filled}{'░' * (width - filled)}]"


class ScanPipeline:
    """End-to-end pipeline with broad discovery across multiple sources."""

    def __init__(self, settings: Settings, min_age_hours: float = 0):
        self._settings = settings
        self._http = httpx.AsyncClient(timeout=30)
        self._tracker = TokenTracker(ttl=300)
        self._scan_cycle = 0
        self._min_age_s = min_age_hours * 3600

        rugcheck_limiter = RateLimiter(calls_per_second=1.0)
        birdeye_limiter = RateLimiter(calls_per_second=0.9)
        helius_limiter = RateLimiter(calls_per_second=5.0)
        dex_limiter = RateLimiter(calls_per_second=3.0)
        gecko_limiter = RateLimiter(calls_per_second=0.15)

        self._rc_client = RetryClient(self._http, rugcheck_limiter, max_retries=2)
        self._be_client = RetryClient(self._http, birdeye_limiter, max_retries=2)
        self._he_client = RetryClient(self._http, helius_limiter, max_retries=2)
        self._dx_client = RetryClient(self._http, dex_limiter, max_retries=1)
        self._gk_client = RetryClient(self._http, gecko_limiter, max_retries=1)

        self._dex_screener = DexScreenerDiscovery(self._dx_client)
        self._gecko = GeckoTerminalDiscovery(self._gk_client)
        self._birdeye = BirdeyeDiscovery(settings.birdeye_api_key, self._be_client)
        self._helius = HeliusClient(
            settings.helius_rpc_url, settings.helius_api_key, self._he_client
        )
        self._rugcheck = RugCheckScanner(self._rc_client)
        self._birdeye_security = BirdeyeSecurityScanner(
            settings.birdeye_api_key, self._be_client
        )
        self._feature_builder = FeatureBuilder(
            self._helius, self._birdeye, self._rugcheck, self._birdeye_security
        )
        self._scorer = TokenScorer()
        self._semaphore = asyncio.Semaphore(CONCURRENCY)

    async def discover(self) -> list[TokenLaunch]:
        """Discover tokens from multiple sources with rotation."""
        self._scan_cycle += 1
        self._tracker.cleanup()

        batches: list[list[TokenLaunch]] = []

        dex_latest, dex_boosted, dex_top = await asyncio.gather(
            self._dex_screener.get_latest_solana_pairs(),
            self._dex_screener.get_boosted_tokens(),
            self._dex_screener.get_top_boosted_tokens(),
            return_exceptions=True,
        )
        for result in [dex_latest, dex_boosted, dex_top]:
            if isinstance(result, list):
                batches.append(result)

        search_term = random.choice(SEARCH_TERMS)
        try:
            search_results = await self._dex_screener.search_pairs(search_term)
            batches.append(search_results)
        except Exception:
            pass

        gecko_trending, gecko_new = await asyncio.gather(
            self._gecko.get_trending_pools(),
            self._gecko.get_new_pools(),
            return_exceptions=True,
        )
        for result in [gecko_trending, gecko_new]:
            if isinstance(result, list):
                batches.append(result)

        all_launches: list[TokenLaunch] = []
        for batch in batches:
            for launch in batch:
                if launch.mint_address and self._tracker.is_new(launch.mint_address):
                    all_launches.append(launch)

        source_counts = [len(b) if isinstance(b, list) else 0 for b in batches]
        log.info(
            "discovered_tokens",
            new=len(all_launches),
            sources=len(batches),
            source_counts=source_counts,
            tracker_total=self._tracker.total_seen,
            search_term=search_term,
        )
        return all_launches

    async def enrich_from_dexscreener(self, launch: TokenLaunch) -> TokenLaunch:
        pairs = await self._dex_screener.get_token_pairs(launch.mint_address)
        if not pairs or not isinstance(pairs, list) or len(pairs) == 0:
            return launch

        pair = pairs[0]
        launch.name = pair.get("baseToken", {}).get("name", launch.name)
        launch.symbol = pair.get("baseToken", {}).get("symbol", launch.symbol)
        launch.price_usd = _safe_float(pair.get("priceUsd"))
        launch.market_cap_usd = _safe_float(pair.get("marketCap")) or _safe_float(pair.get("fdv"))
        launch.liquidity_usd = _safe_float(
            (pair.get("liquidity") or {}).get("usd")
        )
        launch.volume_24h_usd = _safe_float(
            (pair.get("volume") or {}).get("h24")
        )
        launch.pair_address = pair.get("pairAddress", "")
        launch.dex_id = pair.get("dexId", "")

        dex = (launch.dex_id or "").lower()
        if "pump" in dex:
            launch.platform = LaunchPlatform.PUMP_FUN
        elif "raydium" in dex:
            launch.platform = LaunchPlatform.RAYDIUM_LAUNCHLAB
        elif "meteora" in dex:
            launch.platform = LaunchPlatform.METEORA_DBC

        created_at = pair.get("pairCreatedAt")
        if created_at:
            try:
                launch.created_at = datetime.fromtimestamp(created_at / 1000, tz=timezone.utc)
            except (ValueError, TypeError, OSError):
                pass

        pc = pair.get("priceChange") or {}
        launch.price_change_5m = _safe_float(pc.get("m5")) or 0
        launch.price_change_1h = _safe_float(pc.get("h1")) or 0
        launch.price_change_6h = _safe_float(pc.get("h6")) or 0
        launch.price_change_24h = _safe_float(pc.get("h24")) or 0

        vol = pair.get("volume") or {}
        launch.volume_5m = _safe_float(vol.get("m5")) or 0
        launch.volume_1h = _safe_float(vol.get("h1")) or 0
        launch.volume_6h = _safe_float(vol.get("h6")) or 0

        txns = pair.get("txns") or {}
        m5 = txns.get("m5") or {}
        h1 = txns.get("h1") or {}
        launch.buys_5m = int(m5.get("buys", 0))
        launch.sells_5m = int(m5.get("sells", 0))
        launch.buys_1h = int(h1.get("buys", 0))
        launch.sells_1h = int(h1.get("sells", 0))

        return launch

    async def process_token(self, launch: TokenLaunch) -> ScoredToken | None:
        async with self._semaphore:
            try:
                launch = await self.enrich_from_dexscreener(launch)

                if self._min_age_s > 0 and launch.created_at:
                    age_s = (datetime.now(timezone.utc) - launch.created_at).total_seconds()
                    if age_s < self._min_age_s:
                        return None

                features = await self._feature_builder.build(launch)
                flat = features.to_flat_dict()
                prediction = self._scorer.score(flat, feature_vector=features)
                return ScoredToken(launch=launch, features=features, prediction=prediction)
            except Exception:
                log.exception("process_token_failed", mint=launch.mint_address[:16])
                return None

    async def scan_once(self, max_tokens: int = 40) -> list[ScoredToken]:
        launches = await self.discover()
        launches = launches[:max_tokens]

        if not launches:
            log.info("no_new_tokens")
            return []

        log.info("processing_tokens", count=len(launches))

        tasks = [self.process_token(launch) for launch in launches]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        scored: list[ScoredToken] = []
        for r in results:
            if isinstance(r, ScoredToken):
                scored.append(r)
            elif isinstance(r, BaseException):
                log.warning("token_processing_error", error=str(r))

        scored.sort(key=lambda s: s.prediction.risk_adjusted_score, reverse=True)
        return scored

    async def scan_loop(self, interval_seconds: int = 60, max_tokens: int = 40):
        log.info("scan_loop_started", interval=interval_seconds)
        while True:
            try:
                scored = await self.scan_once(max_tokens=max_tokens)
                print_results(scored)
            except Exception:
                log.exception("scan_cycle_error")
            await asyncio.sleep(interval_seconds)

    async def close(self):
        await self._http.aclose()


def print_results(scored: list[ScoredToken]):
    if not scored:
        print("\n  No new tokens found this cycle.\n")
        return

    print(f"\n{'═' * 60}")
    print(f"  SCAN RESULTS — {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}")
    print(f"  {len(scored)} tokens scored")
    print(f"{'═' * 60}")

    top = [s for s in scored if s.prediction.risk_adjusted_score > 0]
    rejected = [s for s in scored if s.prediction.risk_adjusted_score == 0]

    if top:
        print(f"\n  TOP {len(top)} TOKENS (ranked by risk-adjusted score):")
        for s in top[:10]:
            print(s.summary())

    if rejected:
        print(f"\n  {len(rejected)} tokens filtered out (high risk / low liquidity)")
        for s in rejected[:5]:
            name = s.launch.name or s.launch.mint_address[:16]
            print(f"    x {name} — P(rug)={s.prediction.p_rug:.0%}")

    print()


def _safe_float(val) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None
