"""Helius RPC client for Solana on-chain data.

Provides deployer history, token holder data, parsed transactions, and
account info needed for feature engineering.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import httpx
import structlog

from src.utils.rate_limit import RetryClient

log = structlog.get_logger()

LAMPORTS_PER_SOL = 1_000_000_000


@dataclass
class DeployerProfile:
    address: str
    sol_balance: float
    prior_token_mints: list[str]
    prior_token_count: int
    account_age_slots: int | None = None


@dataclass
class TokenHolderInfo:
    owner: str
    amount: float
    pct_of_supply: float


class HeliusClient:
    """Async client for Helius enhanced Solana RPC."""

    def __init__(self, rpc_url: str, api_key: str, client: RetryClient):
        self._rpc_url = rpc_url
        self._api_key = api_key
        self._client = client
        self._req_id = 0

    async def _rpc(self, method: str, params: list | None = None) -> dict | None:
        self._req_id += 1
        body = {
            "jsonrpc": "2.0",
            "id": self._req_id,
            "method": method,
            "params": params or [],
        }
        try:
            resp = await self._client.post(self._rpc_url, json=body)
            resp.raise_for_status()
            data = resp.json()
            if "error" in data:
                log.warning("rpc_error", method=method, error=data["error"])
                return None
            return data.get("result")
        except httpx.HTTPError:
            log.warning("helius_rpc_failed", method=method)
            return None

    async def get_sol_balance(self, address: str) -> float:
        result = await self._rpc("getBalance", [address])
        if result is None:
            return 0.0
        return result.get("value", 0) / LAMPORTS_PER_SOL

    async def get_token_accounts_by_owner(self, owner: str) -> list[dict]:
        """Get all SPL token accounts owned by a wallet."""
        result = await self._rpc(
            "getTokenAccountsByOwner",
            [
                owner,
                {"programId": "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"},
                {"encoding": "jsonParsed"},
            ],
        )
        if result is None:
            return []
        return result.get("value", [])

    async def get_token_largest_accounts(self, mint: str) -> list[TokenHolderInfo]:
        """Get top 20 holders of a token by mint address."""
        result = await self._rpc("getTokenLargestAccounts", [mint])
        if result is None:
            return []
        accounts = result.get("value", [])
        total_raw = sum(float(a.get("uiAmount") or a.get("amount", 0)) for a in accounts)
        holders = []
        for acc in accounts:
            amount = float(acc.get("uiAmount") or acc.get("amount", 0))
            pct = (amount / total_raw * 100) if total_raw > 0 else 0
            holders.append(TokenHolderInfo(
                owner=acc.get("address", ""),
                amount=amount,
                pct_of_supply=pct,
            ))
        return holders

    async def get_token_supply(self, mint: str) -> float:
        result = await self._rpc("getTokenSupply", [mint])
        if result is None:
            return 0.0
        return float(result.get("value", {}).get("uiAmount", 0))

    async def get_signatures_for_address(
        self, address: str, limit: int = 100
    ) -> list[dict]:
        """Get recent transaction signatures for an address."""
        result = await self._rpc(
            "getSignaturesForAddress",
            [address, {"limit": limit}],
        )
        return result or []

    async def get_parsed_transactions(self, signatures: list[str]) -> list[dict]:
        """Fetch parsed transactions via Helius enhanced API."""
        if not signatures:
            return []
        url = f"https://api.helius.xyz/v0/transactions/?api-key={self._api_key}"
        try:
            resp = await self._client.post(url, json={"transactions": signatures[:100]})
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError:
            log.exception("helius_parsed_tx_failed")
            return []

    async def get_deployer_profile(self, deployer_address: str) -> DeployerProfile:
        """Build a deployer profile: SOL balance + prior token history."""
        balance, token_accounts = await asyncio.gather(
            self.get_sol_balance(deployer_address),
            self.get_token_accounts_by_owner(deployer_address),
        )

        prior_mints = []
        for acc in token_accounts:
            info = acc.get("account", {}).get("data", {}).get("parsed", {}).get("info", {})
            mint = info.get("mint", "")
            if mint:
                prior_mints.append(mint)

        return DeployerProfile(
            address=deployer_address,
            sol_balance=balance,
            prior_token_mints=prior_mints,
            prior_token_count=len(prior_mints),
        )

    async def get_account_info(self, address: str) -> dict | None:
        result = await self._rpc("getAccountInfo", [address, {"encoding": "jsonParsed"}])
        return result
