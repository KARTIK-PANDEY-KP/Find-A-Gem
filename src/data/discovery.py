"""Token discovery pipeline — finds new Solana memecoin launches.

Uses multiple sources for broad coverage:
  1. DEX Screener — latest profiles, boosted tokens, top boosted, search
  2. GeckoTerminal — trending pools, new pools on Solana
  3. Seen-token rotation — tokens expire from the seen set after a cooldown,
     allowing re-evaluation as their market conditions change
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

import httpx
import structlog

from src.utils.rate_limit import RetryClient

log = structlog.get_logger()

SEEN_TOKEN_TTL = 300  # re-evaluate tokens after 5 min


class LaunchPhase(Enum):
    BONDING = "bonding"
    MIGRATING = "migrating"
    POST_MIGRATION = "post_migration"
    COOLING = "cooling"


class LaunchPlatform(Enum):
    PUMP_FUN = "pump_fun"
    PUMP_SWAP = "pump_swap"
    RAYDIUM_LAUNCHLAB = "raydium_launchlab"
    METEORA_DBC = "meteora_dbc"
    UNKNOWN = "unknown"


@dataclass
class TokenLaunch:
    mint_address: str
    name: str
    symbol: str
    platform: LaunchPlatform
    phase: LaunchPhase
    created_at: datetime
    discovered_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    deployer: str | None = None
    market_cap_usd: float | None = None
    liquidity_usd: float | None = None
    price_usd: float | None = None
    volume_24h_usd: float | None = None
    pair_address: str | None = None
    dex_id: str | None = None
    price_change_5m: float = 0.0
    price_change_1h: float = 0.0
    price_change_6h: float = 0.0
    price_change_24h: float = 0.0
    volume_5m: float = 0.0
    volume_1h: float = 0.0
    volume_6h: float = 0.0
    buys_5m: int = 0
    sells_5m: int = 0
    buys_1h: int = 0
    sells_1h: int = 0


class DexScreenerDiscovery:
    """Discover Solana tokens via DEX Screener — multiple endpoints for diversity."""

    BASE_URL = "https://api.dexscreener.com"

    def __init__(self, client: RetryClient):
        self._client = client

    async def get_latest_solana_pairs(self) -> list[TokenLaunch]:
        url = f"{self.BASE_URL}/token-profiles/latest/v1"
        try:
            resp = await self._client.get(url)
            resp.raise_for_status()
            return self._parse_profiles(resp.json())
        except httpx.HTTPError:
            log.warning("dexscreener_latest_failed")
            return []

    async def get_boosted_tokens(self) -> list[TokenLaunch]:
        url = f"{self.BASE_URL}/token-boosts/latest/v1"
        try:
            resp = await self._client.get(url)
            resp.raise_for_status()
            return self._parse_profiles(resp.json())
        except httpx.HTTPError:
            log.warning("dexscreener_boosted_failed")
            return []

    async def get_top_boosted_tokens(self) -> list[TokenLaunch]:
        url = f"{self.BASE_URL}/token-boosts/top/v1"
        try:
            resp = await self._client.get(url)
            resp.raise_for_status()
            return self._parse_profiles(resp.json())
        except httpx.HTTPError:
            log.warning("dexscreener_top_boosted_failed")
            return []

    async def search_pairs(self, query: str) -> list[TokenLaunch]:
        url = f"{self.BASE_URL}/latest/dex/search"
        try:
            resp = await self._client.get(url, params={"q": query})
            resp.raise_for_status()
            data = resp.json()
            pairs = data.get("pairs") or []
            return self._parse_search_pairs(pairs)
        except httpx.HTTPError:
            log.warning("dexscreener_search_failed", query=query)
            return []

    async def get_token_pairs(self, mint_address: str) -> list[dict] | None:
        url = f"{self.BASE_URL}/tokens/v1/solana/{mint_address}"
        try:
            resp = await self._client.get(url)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError:
            log.warning("dexscreener_token_failed", mint=mint_address[:16])
            return None

    def _parse_profiles(self, data: list[dict]) -> list[TokenLaunch]:
        launches = []
        for item in data:
            if item.get("chainId") != "solana":
                continue
            addr = item.get("tokenAddress", "")
            if addr:
                launches.append(TokenLaunch(
                    mint_address=addr,
                    name=item.get("description", ""),
                    symbol="",
                    platform=LaunchPlatform.UNKNOWN,
                    phase=LaunchPhase.POST_MIGRATION,
                    created_at=datetime.now(timezone.utc),
                ))
        return launches

    def _parse_search_pairs(self, pairs: list[dict]) -> list[TokenLaunch]:
        launches = []
        for pair in pairs:
            if pair.get("chainId") != "solana":
                continue
            base = pair.get("baseToken") or {}
            addr = base.get("address", "")
            if not addr:
                continue
            launches.append(TokenLaunch(
                mint_address=addr,
                name=base.get("name", ""),
                symbol=base.get("symbol", ""),
                platform=LaunchPlatform.UNKNOWN,
                phase=LaunchPhase.POST_MIGRATION,
                created_at=datetime.now(timezone.utc),
            ))
        return launches


class GeckoTerminalDiscovery:
    """Discover Solana tokens via GeckoTerminal — trending and new pools."""

    BASE_URL = "https://api.geckoterminal.com/api/v2"

    def __init__(self, client: RetryClient):
        self._client = client

    async def get_trending_pools(self) -> list[TokenLaunch]:
        url = f"{self.BASE_URL}/networks/solana/trending_pools"
        return await self._fetch_pools(url, "gecko_trending")

    async def get_new_pools(self) -> list[TokenLaunch]:
        url = f"{self.BASE_URL}/networks/solana/new_pools"
        return await self._fetch_pools(url, "gecko_new")

    async def get_top_pools(self) -> list[TokenLaunch]:
        url = f"{self.BASE_URL}/networks/solana/pools"
        return await self._fetch_pools(url, "gecko_top")

    async def _fetch_pools(self, url: str, source: str) -> list[TokenLaunch]:
        headers = {"Accept": "application/json;version=20230203"}
        try:
            resp = await self._client.get(url, headers=headers)
            resp.raise_for_status()
            data = resp.json().get("data") or []
            return self._parse_pools(data)
        except httpx.HTTPError:
            log.warning(f"{source}_fetch_failed")
            return []

    def _parse_pools(self, pools: list[dict]) -> list[TokenLaunch]:
        launches = []
        seen_addrs: set[str] = set()
        for pool in pools:
            attrs = pool.get("attributes") or {}
            rels = pool.get("relationships") or {}
            base_token = rels.get("base_token", {}).get("data", {})
            token_id = base_token.get("id", "")
            if not token_id:
                continue
            addr = token_id.split("_")[-1] if "_" in token_id else token_id
            if not addr or addr in seen_addrs:
                continue
            seen_addrs.add(addr)
            launches.append(TokenLaunch(
                mint_address=addr,
                name=attrs.get("name", ""),
                symbol="",
                platform=LaunchPlatform.UNKNOWN,
                phase=LaunchPhase.POST_MIGRATION,
                created_at=datetime.now(timezone.utc),
            ))
        return launches


class TokenTracker:
    """Tracks seen tokens with TTL-based expiry for re-evaluation."""

    def __init__(self, ttl: float = SEEN_TOKEN_TTL):
        self._seen: dict[str, float] = {}
        self._ttl = ttl

    def is_new(self, mint: str) -> bool:
        now = time.monotonic()
        if mint in self._seen:
            if (now - self._seen[mint]) < self._ttl:
                return False
        self._seen[mint] = now
        return True

    def mark_seen(self, mint: str):
        self._seen[mint] = time.monotonic()

    def cleanup(self):
        now = time.monotonic()
        expired = [m for m, t in self._seen.items() if (now - t) > self._ttl * 3]
        for m in expired:
            del self._seen[m]

    @property
    def total_seen(self) -> int:
        return len(self._seen)


class BirdeyeDiscovery:
    """Discover new Solana tokens via Birdeye API."""

    BASE_URL = "https://public-api.birdeye.so"

    def __init__(self, api_key: str, client: RetryClient):
        self._api_key = api_key
        self._client = client

    async def get_new_listings(self, limit: int = 50) -> list[dict]:
        url = f"{self.BASE_URL}/defi/v3/token/new_listing"
        headers = {"X-API-KEY": self._api_key, "x-chain": "solana"}
        params = {"limit": limit}
        try:
            resp = await self._client.get(url, headers=headers, params=params)
            resp.raise_for_status()
            return resp.json().get("data", {}).get("items", [])
        except httpx.HTTPError:
            log.warning("birdeye_new_listings_failed")
            return []

    async def get_token_security(self, mint_address: str) -> dict | None:
        url = f"{self.BASE_URL}/defi/token_security"
        headers = {"X-API-KEY": self._api_key, "x-chain": "solana"}
        params = {"address": mint_address}
        try:
            resp = await self._client.get(url, headers=headers, params=params)
            if resp.status_code == 401:
                return None
            resp.raise_for_status()
            return resp.json().get("data")
        except httpx.HTTPError:
            log.warning("birdeye_security_failed", mint=mint_address[:16])
            return None

    async def get_token_overview(self, mint_address: str) -> dict | None:
        url = f"{self.BASE_URL}/defi/token_overview"
        headers = {"X-API-KEY": self._api_key, "x-chain": "solana"}
        params = {"address": mint_address}
        try:
            resp = await self._client.get(url, headers=headers, params=params)
            if resp.status_code == 401:
                return None
            resp.raise_for_status()
            return resp.json().get("data")
        except httpx.HTTPError:
            log.warning("birdeye_overview_failed", mint=mint_address[:16])
            return None
