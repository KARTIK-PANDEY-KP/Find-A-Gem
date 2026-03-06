"""Scan for coins most likely to pump 50%+ in the next hour."""

from __future__ import annotations

import asyncio
import warnings
from datetime import datetime, timezone

import structlog

from src.pipeline import ScanPipeline, ScoredToken
from src.utils.config import Settings

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(30),  # WARNING+ only
)


def print_pump_candidates(scored: list[ScoredToken]):
    now = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    print(f"\n{'═' * 70}")
    print(f"  PUMP CANDIDATES — {now}")
    print(f"  Target: 50%+ increase in 1 hour")
    print(f"  Tokens scanned: {len(scored)}")
    print(f"{'═' * 70}")

    candidates = [
        s for s in scored
        if s.prediction.risk_adjusted_score > 0
        and s.prediction.p_pump >= 0.05
        and s.prediction.exec_quality > 0
    ]

    candidates.sort(key=lambda s: s.prediction.risk_adjusted_score, reverse=True)

    if not candidates:
        print("\n  No strong pump candidates found this scan.")
        print("  (All tokens either too risky, too illiquid, or too weak.)\n")
        return

    print(f"\n  {len(candidates)} candidates found:\n")

    for i, s in enumerate(candidates[:20], 1):
        p = s.prediction
        launch = s.launch
        name = launch.name or launch.symbol or launch.mint_address[:12]
        liq = launch.liquidity_usd or 0
        mcap = launch.market_cap_usd or 0
        vol = launch.volume_24h_usd or 0
        price = launch.price_usd or 0

        safety_pct = p.p_survive * 100
        pump_pct = p.p_pump * 100
        exec_pct = p.exec_quality * 100

        if safety_pct >= 90:
            safety_icon = "+"
        elif safety_pct >= 70:
            safety_icon = "~"
        else:
            safety_icon = "!"

        print(f"  {i:2d}. {name}")
        print(f"      Mint:  {launch.mint_address}")
        print(f"      DEX:   {launch.platform.value} | {launch.dex_id or 'n/a'}")
        print(f"      Price: ${price:.10f}")
        print(f"      MCap:  ${mcap:>12,.0f}  |  Liq: ${liq:>10,.0f}  |  Vol24h: ${vol:>10,.0f}")
        print(f"      ───────────────────────────────────────────────")
        print(f"      Pump:   {pump_pct:5.1f}%    Safety: {safety_pct:5.1f}% {safety_icon}   Exec: {exec_pct:5.1f}%")
        print(f"      SCORE:  {p.risk_adjusted_score:.4f}   (regime: {p.regime_mult:.2f}x)")
        print()

    print(f"{'═' * 70}\n")


async def main():
    settings = Settings.load()
    missing = settings.validate()
    if missing:
        print(f"Missing API keys: {', '.join(missing)}")
        return

    print("\n  Scanning for pump candidates...")
    print("  (fetching from DEX Screener + enriching via Helius/RugCheck)\n")

    pipeline = ScanPipeline(settings)

    try:
        scored = await pipeline.scan_once(max_tokens=30)
        print_pump_candidates(scored)
    finally:
        await pipeline.close()


if __name__ == "__main__":
    asyncio.run(main())
