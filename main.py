"""Entry point for Solana memecoin scanner.

Usage:
    uv run python main.py              # single scan
    uv run python main.py --loop       # continuous scanning
    uv run python main.py --loop 30    # continuous, 30s interval
    uv run python main.py --token <MINT>  # scan a specific token
"""

from __future__ import annotations

import asyncio
import sys
import warnings
from datetime import datetime, timezone

import structlog

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

from src.pipeline import ScanPipeline, print_results
from src.utils.config import Settings

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ],
)
log = structlog.get_logger()


async def scan_single_token(pipeline: ScanPipeline, mint: str):
    """Scan and score a single token by mint address."""
    from src.data.discovery import LaunchPhase, LaunchPlatform, TokenLaunch

    launch = TokenLaunch(
        mint_address=mint,
        name="",
        symbol="",
        platform=LaunchPlatform.UNKNOWN,
        phase=LaunchPhase.POST_MIGRATION,
        created_at=datetime.now(timezone.utc),
    )

    scored = await pipeline.process_token(launch)
    if scored:
        print_results([scored])
    else:
        print(f"\n  Failed to process token {mint}\n")


async def main():
    settings = Settings.load()
    missing = settings.validate()
    if missing:
        print(f"Missing API keys: {', '.join(missing)}")
        print("Please fill in your .env file. See .env.example for reference.")
        sys.exit(1)

    print(f"\n{'═' * 60}")
    print("  SOLANA MEMECOIN SCANNER")
    print(f"  Started at {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print(f"{'═' * 60}\n")

    pipeline = ScanPipeline(settings)

    try:
        if "--token" in sys.argv:
            idx = sys.argv.index("--token")
            if idx + 1 < len(sys.argv):
                mint = sys.argv[idx + 1]
                await scan_single_token(pipeline, mint)
            else:
                print("Usage: --token <MINT_ADDRESS>")
        elif "--loop" in sys.argv:
            idx = sys.argv.index("--loop")
            interval = 60
            if idx + 1 < len(sys.argv):
                try:
                    interval = int(sys.argv[idx + 1])
                except ValueError:
                    pass
            print(f"  Scanning every {interval}s (Ctrl+C to stop)\n")
            await pipeline.scan_loop(interval_seconds=interval)
        else:
            scored = await pipeline.scan_once(max_tokens=15)
            print_results(scored)
    except KeyboardInterrupt:
        print("\n  Scanner stopped.")
    finally:
        await pipeline.close()


if __name__ == "__main__":
    asyncio.run(main())
