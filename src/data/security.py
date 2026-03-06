"""Security and risk scanning for Solana tokens."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import httpx
import structlog

from src.utils.rate_limit import RetryClient

log = structlog.get_logger()


class RiskLevel(Enum):
    SAFE = "safe"
    CAUTION = "caution"
    HIGH_RISK = "high_risk"
    CRITICAL = "critical"


@dataclass
class SecurityReport:
    mint_address: str
    risk_level: RiskLevel
    risk_score: float  # 0 (safe) to 100 (critical)

    mint_authority_active: bool = False
    freeze_authority_active: bool = False
    ownership_renounced: bool = True
    is_honeypot: bool = False
    is_freezable: bool = False
    is_mintable: bool = False
    has_transfer_fee: bool = False
    mutable_metadata: bool = False

    top_10_holders_pct: float = 0.0
    creator_balance_pct: float = 0.0
    liquidity_burned_pct: float = 0.0
    liquidity_locked_pct: float = 0.0
    lp_holder_count: int = 0

    on_jupiter_strict: bool = False
    rugcheck_score: float | None = None
    details: dict | None = None


class RugCheckScanner:
    """Scan tokens using RugCheck API."""

    BASE_URL = "https://api.rugcheck.xyz/v1"

    def __init__(self, client: RetryClient):
        self._client = client

    async def scan_token(self, mint_address: str) -> dict | None:
        """Get RugCheck report for a Solana token."""
        url = f"{self.BASE_URL}/tokens/{mint_address}/report"
        try:
            resp = await self._client.get(url)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError:
            log.warning("rugcheck_scan_failed", mint=mint_address[:16])
            return None

    def parse_report(self, raw: dict) -> SecurityReport:
        """Parse RugCheck API response into a SecurityReport."""
        risks = raw.get("risks", [])
        risk_names = {r.get("name", "") for r in risks}

        top_holders = raw.get("topHolders") or []
        top_10_pct = sum(h.get("pct", 0) for h in top_holders[:10]) * 100

        score = raw.get("score", 0)
        if score >= 800:
            level = RiskLevel.SAFE
        elif score >= 500:
            level = RiskLevel.CAUTION
        elif score >= 200:
            level = RiskLevel.HIGH_RISK
        else:
            level = RiskLevel.CRITICAL

        return SecurityReport(
            mint_address=raw.get("mint", ""),
            risk_level=level,
            risk_score=max(0, 100 - (score / 10)),
            mint_authority_active="Mutable" in str(risk_names),
            freeze_authority_active="Freeze Authority still enabled" in risk_names,
            ownership_renounced="Ownership Renounced" not in risk_names,
            is_mintable="Mint Authority still enabled" in risk_names,
            top_10_holders_pct=top_10_pct,
            rugcheck_score=score,
            details=raw,
        )


class BirdeyeSecurityScanner:
    """Scan tokens using Birdeye Security API."""

    BASE_URL = "https://public-api.birdeye.so"

    def __init__(self, api_key: str, client: RetryClient):
        self._api_key = api_key
        self._client = client

    async def scan_token(self, mint_address: str) -> dict | None:
        """Get Birdeye security data for a token."""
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

    def parse_report(self, raw: dict) -> SecurityReport:
        """Parse Birdeye security response into a SecurityReport."""
        is_honeypot = raw.get("isHoneypot", False)
        mint_auth = raw.get("isMintable", False)
        freeze_auth = raw.get("isFreezable", False)
        top10 = raw.get("top10HolderPercent", 0)
        creator_pct = raw.get("creatorPercentage", 0)

        score = 0.0
        if is_honeypot:
            score += 40
        if mint_auth:
            score += 20
        if freeze_auth:
            score += 20
        if top10 > 50:
            score += 10
        if creator_pct > 10:
            score += 10

        if score >= 60:
            level = RiskLevel.CRITICAL
        elif score >= 30:
            level = RiskLevel.HIGH_RISK
        elif score >= 10:
            level = RiskLevel.CAUTION
        else:
            level = RiskLevel.SAFE

        return SecurityReport(
            mint_address=raw.get("address", ""),
            risk_level=level,
            risk_score=score,
            mint_authority_active=mint_auth,
            freeze_authority_active=freeze_auth,
            is_honeypot=is_honeypot,
            is_freezable=freeze_auth,
            is_mintable=mint_auth,
            top_10_holders_pct=top10,
            creator_balance_pct=creator_pct,
            details=raw,
        )


async def run_security_checks(
    mint_address: str,
    rugcheck: RugCheckScanner,
    birdeye: BirdeyeSecurityScanner | None = None,
) -> SecurityReport | None:
    """Run all available security checks and return worst-case report."""
    report = None

    rc_raw = await rugcheck.scan_token(mint_address)
    if rc_raw:
        report = rugcheck.parse_report(rc_raw)

    if birdeye:
        be_raw = await birdeye.scan_token(mint_address)
        if be_raw:
            be_report = birdeye.parse_report(be_raw)
            if report is None or be_report.risk_score > report.risk_score:
                report = be_report

    return report
