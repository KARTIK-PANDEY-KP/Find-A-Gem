"""Configuration loaded from .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    helius_api_key: str
    helius_rpc_url: str
    birdeye_api_key: str
    dune_api_key: str
    dexscreener_api_url: str = "https://api.dexscreener.com"
    rugcheck_api_url: str = "https://api.rugcheck.xyz/v1"
    jupiter_api_url: str = "https://quote-api.jup.ag"

    @classmethod
    def load(cls, env_path: str | Path | None = None) -> Settings:
        if env_path is None:
            env_path = Path(__file__).resolve().parents[2] / ".env"
        load_dotenv(env_path)

        helius_key = os.environ.get("HELIUS_API_KEY", "")
        return cls(
            helius_api_key=helius_key,
            helius_rpc_url=os.environ.get(
                "HELIUS_RPC_URL",
                f"https://mainnet.helius-rpc.com/?api-key={helius_key}",
            ),
            birdeye_api_key=os.environ.get("BIRDEYE_API_KEY", ""),
            dune_api_key=os.environ.get("DUNE_API_KEY", ""),
        )

    def validate(self) -> list[str]:
        """Return list of missing required keys."""
        missing = []
        if not self.helius_api_key:
            missing.append("HELIUS_API_KEY")
        if not self.birdeye_api_key:
            missing.append("BIRDEYE_API_KEY")
        return missing
