"""On-chain transaction analysis via Helius Enhanced Transactions API.

Parses recent token transactions to compute:
  - Sniper detection (buyers in first 0/1/5/10 seconds)
  - Early buyer concentration and PnL
  - Dev wallet hold ratio tracking
  - Realized/unrealized PnL estimates for holder groups
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone

import structlog

from src.data.helius import HeliusClient, TokenHolderInfo

log = structlog.get_logger()

SNIPER_WINDOWS = [0, 1, 5, 10]  # seconds after creation


@dataclass
class BuyEvent:
    wallet: str
    timestamp: int
    seconds_after_creation: float
    token_amount: float
    sol_amount: float
    price_per_token: float


@dataclass
class SniperStats:
    window_s: int
    count: int = 0
    ratio: float = 0.0
    hold_pct: float = 0.0
    realized_pnl_mean: float = 0.0
    unrealized_pnl_mean: float = 0.0


@dataclass
class EarlyBuyerStats:
    hold_pct: float = 0.0
    hold_ratio: float = 0.0
    initial_hold_pct: float = 0.0
    realized_pnl_mean: float = 0.0
    unrealized_pnl_mean: float = 0.0


@dataclass
class OnChainMetrics:
    total_buyers: int = 0
    total_sellers: int = 0
    creation_timestamp: int = 0
    current_price: float = 0.0

    snipers: dict[int, SniperStats] = field(default_factory=dict)
    early_top1: EarlyBuyerStats = field(default_factory=EarlyBuyerStats)
    early_top5: EarlyBuyerStats = field(default_factory=EarlyBuyerStats)
    early_top10: EarlyBuyerStats = field(default_factory=EarlyBuyerStats)
    early_top20: EarlyBuyerStats = field(default_factory=EarlyBuyerStats)

    all_realized_pnl_mean: float = 0.0
    all_unrealized_pnl_mean: float = 0.0

    dev_hold_pct: float = 0.0
    dev_hold_ratio: float = 1.0
    dev_initial_hold_pct: float = 0.0

    top_100_realized_pnl_mean: float = 0.0
    top_100_unrealized_pnl_mean: float = 0.0

    def __post_init__(self):
        if not self.snipers:
            self.snipers = {w: SniperStats(window_s=w) for w in SNIPER_WINDOWS}


class OnChainAnalyzer:
    """Analyzes on-chain transactions for a token to extract MemeTrans features."""

    def __init__(self, helius: HeliusClient):
        self._helius = helius

    async def analyze(
        self,
        mint: str,
        creation_ts: int,
        current_price: float,
        holders: list[TokenHolderInfo],
        deployer: str | None = None,
        tx_limit: int = 80,
    ) -> OnChainMetrics:
        metrics = OnChainMetrics(
            creation_timestamp=creation_ts,
            current_price=current_price,
        )

        sigs_raw = await self._helius.get_signatures_for_address(mint, limit=tx_limit)
        if not sigs_raw:
            self._fill_from_holders(metrics, holders, deployer)
            return metrics

        signatures = [s.get("signature") for s in sigs_raw if s.get("signature")]
        if not signatures:
            self._fill_from_holders(metrics, holders, deployer)
            return metrics

        parsed_txs = await self._helius.get_parsed_transactions(signatures[:100])

        buy_events = self._extract_buys(parsed_txs, mint, creation_ts)
        sell_wallets = self._extract_sellers(parsed_txs, mint)

        metrics.total_buyers = len({b.wallet for b in buy_events})
        metrics.total_sellers = len(sell_wallets)

        self._compute_sniper_stats(metrics, buy_events, holders)
        self._compute_early_buyer_stats(metrics, buy_events, holders, current_price)
        self._compute_pnl_estimates(metrics, buy_events, holders, current_price, sell_wallets)
        self._compute_dev_stats(metrics, holders, deployer, buy_events)

        return metrics

    def _extract_buys(
        self, parsed_txs: list[dict], mint: str, creation_ts: int
    ) -> list[BuyEvent]:
        buys: list[BuyEvent] = []
        for tx in parsed_txs:
            if not isinstance(tx, dict):
                continue

            tx_type = tx.get("type", "")
            timestamp = tx.get("timestamp", 0)
            if not timestamp:
                continue

            seconds_after = timestamp - creation_ts

            token_transfers = tx.get("tokenTransfers") or []
            native_transfers = tx.get("nativeTransfers") or []

            for tt in token_transfers:
                token_mint = tt.get("mint", "")
                if token_mint != mint:
                    continue

                to_addr = tt.get("toUserAccount") or tt.get("toTokenAccount", "")
                amount = tt.get("tokenAmount", 0)
                if not to_addr or not amount:
                    continue

                sol_spent = 0.0
                fee_payer = tx.get("feePayer", "")
                for nt in native_transfers:
                    if nt.get("fromUserAccount") == fee_payer:
                        sol_spent += nt.get("amount", 0) / 1e9

                price = sol_spent / amount if amount > 0 and sol_spent > 0 else 0

                buys.append(BuyEvent(
                    wallet=to_addr,
                    timestamp=timestamp,
                    seconds_after_creation=seconds_after,
                    token_amount=amount,
                    sol_amount=sol_spent,
                    price_per_token=price,
                ))

        buys.sort(key=lambda b: b.timestamp)
        return buys

    def _extract_sellers(self, parsed_txs: list[dict], mint: str) -> set[str]:
        sellers: set[str] = set()
        for tx in parsed_txs:
            if not isinstance(tx, dict):
                continue
            for tt in (tx.get("tokenTransfers") or []):
                if tt.get("mint") == mint:
                    from_addr = tt.get("fromUserAccount") or tt.get("fromTokenAccount", "")
                    if from_addr:
                        sellers.add(from_addr)
        return sellers

    def _compute_sniper_stats(
        self, metrics: OnChainMetrics, buys: list[BuyEvent], holders: list[TokenHolderInfo]
    ):
        holder_map = {h.owner: h.pct_of_supply for h in holders}
        total_buyers = max(1, len({b.wallet for b in buys}))

        for window in SNIPER_WINDOWS:
            sniper_wallets = {
                b.wallet for b in buys
                if b.seconds_after_creation <= window
            }
            count = len(sniper_wallets)

            hold_pct = sum(holder_map.get(w, 0) for w in sniper_wallets)

            metrics.snipers[window] = SniperStats(
                window_s=window,
                count=count,
                ratio=count / total_buyers,
                hold_pct=hold_pct / 100 if hold_pct > 1 else hold_pct,
            )

    def _compute_early_buyer_stats(
        self,
        metrics: OnChainMetrics,
        buys: list[BuyEvent],
        holders: list[TokenHolderInfo],
        current_price: float,
    ):
        if not buys:
            return

        seen: set[str] = set()
        unique_early: list[BuyEvent] = []
        for b in buys:
            if b.wallet not in seen:
                seen.add(b.wallet)
                unique_early.append(b)

        holder_map = {h.owner: h.pct_of_supply for h in holders}

        for n, attr_name in [(1, "early_top1"), (5, "early_top5"),
                              (10, "early_top10"), (20, "early_top20")]:
            group = unique_early[:n]
            if not group:
                continue

            wallets = {b.wallet for b in group}
            hold_pct = sum(holder_map.get(w, 0) for w in wallets)
            initial_hold_pct = sum(b.token_amount for b in group)
            total_bought = sum(b.token_amount for b in buys)
            initial_ratio = initial_hold_pct / total_bought if total_bought > 0 else 0

            entry_prices = [b.price_per_token for b in group if b.price_per_token > 0]
            avg_entry = sum(entry_prices) / len(entry_prices) if entry_prices else 0

            unrealized_pnl = 0.0
            if avg_entry > 0 and current_price > 0:
                unrealized_pnl = (current_price - avg_entry) / avg_entry

            hold_pct_norm = hold_pct / 100 if hold_pct > 1 else hold_pct
            initial_norm = initial_ratio
            hold_ratio = hold_pct_norm / (initial_norm + 1e-8) if initial_norm > 0 else 1.0

            stats = EarlyBuyerStats(
                hold_pct=hold_pct_norm,
                hold_ratio=min(hold_ratio, 10.0),
                initial_hold_pct=initial_norm,
                unrealized_pnl_mean=unrealized_pnl,
            )
            setattr(metrics, attr_name, stats)

    def _compute_pnl_estimates(
        self,
        metrics: OnChainMetrics,
        buys: list[BuyEvent],
        holders: list[TokenHolderInfo],
        current_price: float,
        sell_wallets: set[str],
    ):
        if not buys or current_price <= 0:
            return

        buy_wallets = {b.wallet for b in buys}
        holder_wallets = {h.owner for h in holders}

        realized_pnls: list[float] = []
        unrealized_pnls: list[float] = []

        wallet_entry: dict[str, float] = {}
        for b in buys:
            if b.wallet not in wallet_entry and b.price_per_token > 0:
                wallet_entry[b.wallet] = b.price_per_token

        for wallet, entry_price in wallet_entry.items():
            if entry_price <= 0:
                continue
            pnl = (current_price - entry_price) / entry_price

            if wallet in sell_wallets and wallet not in holder_wallets:
                realized_pnls.append(pnl)
            elif wallet in holder_wallets:
                unrealized_pnls.append(pnl)

        metrics.all_realized_pnl_mean = (
            sum(realized_pnls) / len(realized_pnls) if realized_pnls else 0
        )
        metrics.all_unrealized_pnl_mean = (
            sum(unrealized_pnls) / len(unrealized_pnls) if unrealized_pnls else 0
        )

        top_100_wallets = {h.owner for h in holders[:min(100, len(holders))]}
        top_unrealized = [
            (current_price - wallet_entry.get(w, current_price)) / (wallet_entry.get(w, current_price) + 1e-12)
            for w in top_100_wallets if w in wallet_entry
        ]
        metrics.top_100_unrealized_pnl_mean = (
            sum(top_unrealized) / len(top_unrealized) if top_unrealized else 0
        )

    def _compute_dev_stats(
        self,
        metrics: OnChainMetrics,
        holders: list[TokenHolderInfo],
        deployer: str | None,
        buys: list[BuyEvent],
    ):
        if not deployer or not holders:
            return

        holder_map = {h.owner: h.pct_of_supply for h in holders}
        dev_hold_pct = holder_map.get(deployer, 0) / 100 if holder_map.get(deployer, 0) > 1 else holder_map.get(deployer, 0)

        dev_buys = [b for b in buys if b.wallet == deployer]
        initial_amount = sum(b.token_amount for b in dev_buys) if dev_buys else 0
        total_bought = sum(b.token_amount for b in buys) if buys else 0
        dev_initial_pct = initial_amount / total_bought if total_bought > 0 else dev_hold_pct

        metrics.dev_hold_pct = dev_hold_pct
        metrics.dev_initial_hold_pct = dev_initial_pct
        metrics.dev_hold_ratio = dev_hold_pct / (dev_initial_pct + 1e-8) if dev_initial_pct > 0 else 1.0

    def _fill_from_holders(
        self, metrics: OnChainMetrics, holders: list[TokenHolderInfo], deployer: str | None
    ):
        """Fallback when transaction data is unavailable — estimate from holder snapshot."""
        if not holders:
            return

        pcts = [h.pct_of_supply / 100 if h.pct_of_supply > 1 else h.pct_of_supply for h in holders]

        for n, attr_name in [(1, "early_top1"), (5, "early_top5"),
                              (10, "early_top10"), (20, "early_top20")]:
            hold_pct = sum(pcts[:n])
            setattr(metrics, attr_name, EarlyBuyerStats(
                hold_pct=hold_pct,
                hold_ratio=1.0,
                initial_hold_pct=hold_pct,
            ))

        if deployer:
            holder_map = {h.owner: h.pct_of_supply for h in holders}
            dev_pct = holder_map.get(deployer, 0)
            dev_pct = dev_pct / 100 if dev_pct > 1 else dev_pct
            metrics.dev_hold_pct = dev_pct
            metrics.dev_initial_hold_pct = dev_pct
            metrics.dev_hold_ratio = 1.0
