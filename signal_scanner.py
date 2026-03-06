"""Continuous signal scanner — runs forever, outputs pump candidates to signals.jsonl.

Usage:
    uv run python signal_scanner.py                # scan every 60s
    uv run python signal_scanner.py --interval 30  # scan every 30s
    uv run python signal_scanner.py --tokens 40    # scan up to 40 tokens per cycle

Outputs signal lines to data/signals.jsonl (consumed by paper_trader.py).
Also prints live updates to the terminal.
"""

from __future__ import annotations

import asyncio
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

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
    wrapper_class=structlog.make_filtering_bound_logger(30),
)

DATA_DIR = Path(__file__).parent / "data"
SIGNALS_FILE = DATA_DIR / "signals.jsonl"

MIN_PUMP_PROB = 0.05
MIN_EXEC_QUALITY = 0.0
MAX_RUG_PROB = 0.95

GEM_PUMP_PROB = 0.30
GEM_MAX_RUG = 0.60
GEM_MIN_EXEC = 0.50
GEM_MIN_SCORE = 0.04
GEM_MIN_LIQUIDITY = 10_000


def scored_to_signal(s: ScoredToken) -> dict:
    p = s.prediction
    launch = s.launch
    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "mint": launch.mint_address,
        "name": launch.name or "",
        "symbol": launch.symbol or "",
        "platform": launch.platform.value,
        "dex_id": launch.dex_id or "",
        "price_usd": launch.price_usd or 0,
        "mcap_usd": launch.market_cap_usd or 0,
        "liquidity_usd": launch.liquidity_usd or 0,
        "volume_24h_usd": launch.volume_24h_usd or 0,
        "volume_5m": launch.volume_5m,
        "buys_5m": launch.buys_5m,
        "sells_5m": launch.sells_5m,
        "price_change_5m": launch.price_change_5m,
        "price_change_1h": launch.price_change_1h,
        "p_rug": round(p.p_rug, 4),
        "p_pump": round(p.p_pump, 4),
        "p_survive": round(p.p_survive, 4),
        "exec_quality": round(p.exec_quality, 4),
        "regime_mult": round(p.regime_mult, 4),
        "composite_score": round(p.composite_score, 6),
        "risk_adj_score": round(p.risk_adjusted_score, 6),
        "is_gem": is_gem(s),
    }


def write_signals(candidates: list[ScoredToken]):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(SIGNALS_FILE, "a") as f:
        for s in candidates:
            f.write(json.dumps(scored_to_signal(s)) + "\n")


def _print(*args, **kwargs):
    print(*args, **kwargs, flush=True)


def print_scan_header(cycle: int, total_scanned: int, candidates_count: int):
    now = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    _print(f"\n{'═' * 72}")
    _print(f"  SCAN #{cycle} — {now}")
    _print(f"  Scanned: {total_scanned} tokens  |  Signals: {candidates_count}")
    _print(f"{'═' * 72}")


def is_gem(s: ScoredToken) -> bool:
    p = s.prediction
    l = s.launch
    return (
        p.p_pump >= GEM_PUMP_PROB
        and p.p_rug <= GEM_MAX_RUG
        and p.exec_quality >= GEM_MIN_EXEC
        and p.risk_adjusted_score >= GEM_MIN_SCORE
        and (l.liquidity_usd or 0) >= GEM_MIN_LIQUIDITY
    )


def print_candidate(i: int, s: ScoredToken):
    p = s.prediction
    l = s.launch
    name = l.name or l.symbol or l.mint_address[:12]
    price = l.price_usd or 0
    mcap = l.market_cap_usd or 0
    liq = l.liquidity_usd or 0

    gem = is_gem(s)
    gem_tag = " ** GEM **" if gem else ""
    risk_tag = "LOW" if p.p_rug < 0.4 else ("MED" if p.p_rug < 0.7 else "HIGH")
    pump_tag = "STRONG" if p.p_pump > 0.3 else ("MOD" if p.p_pump > 0.1 else "WEAK")

    _print(f"\n  {i:2d}. {name} ({l.mint_address[:16]}...){gem_tag}")
    _print(f"      ${price:.10f}  MCap ${mcap:>10,.0f}  Liq ${liq:>10,.0f}")
    _print(f"      Pump: {p.p_pump:5.1%} [{pump_tag}]  "
           f"Safety: {p.p_survive:5.1%} [{risk_tag}]  "
           f"Exec: {p.exec_quality:5.1%}  "
           f"Score: {p.risk_adjusted_score:.4f}")


async def run_scanner(interval: int, max_tokens: int):
    settings = Settings.load()
    missing = settings.validate()
    if missing:
        print(f"Missing API keys: {', '.join(missing)}")
        return

    pipeline = ScanPipeline(settings)
    cycle = 0

    _print(f"\n  SIGNAL SCANNER STARTED")
    _print(f"  Interval: {interval}s  |  Max tokens: {max_tokens}")
    _print(f"  Signals written to: {SIGNALS_FILE}")
    _print(f"  Press Ctrl+C to stop\n")

    try:
        while True:
            cycle += 1
            try:
                scored = await pipeline.scan_once(max_tokens=max_tokens)

                candidates = [
                    s for s in scored
                    if s.prediction.p_pump >= MIN_PUMP_PROB
                    and s.prediction.exec_quality > MIN_EXEC_QUALITY
                    and s.prediction.p_rug < MAX_RUG_PROB
                    and s.prediction.risk_adjusted_score > 0
                ]
                candidates.sort(key=lambda s: s.prediction.risk_adjusted_score, reverse=True)

                gems = [s for s in candidates if is_gem(s)]
                print_scan_header(cycle, len(scored), len(candidates))

                if gems:
                    _print(f"\n  *** {len(gems)} GEM(S) FOUND ***")

                if candidates:
                    write_signals(candidates)
                    for i, s in enumerate(candidates[:15], 1):
                        print_candidate(i, s)
                else:
                    _print("\n  No signals this cycle.")

                rejected_count = len(scored) - len(candidates)
                if rejected_count:
                    _print(f"\n  ({rejected_count} tokens filtered out)")

            except Exception as e:
                _print(f"\n  Scan error: {e}")

            await asyncio.sleep(interval)

    except KeyboardInterrupt:
        print("\n\n  Scanner stopped.")
    finally:
        await pipeline.close()


def main():
    interval = 60
    max_tokens = 50

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--interval" and i + 1 < len(args):
            interval = int(args[i + 1])
            i += 2
        elif args[i] == "--tokens" and i + 1 < len(args):
            max_tokens = int(args[i + 1])
            i += 2
        else:
            i += 1

    asyncio.run(run_scanner(interval, max_tokens))


if __name__ == "__main__":
    main()
