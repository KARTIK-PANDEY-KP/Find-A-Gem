"""Paper trader — takes signals from the scanner, opens virtual positions,
monitors prices via DEX Screener, and closes at profit targets or stop losses.

Usage:
    uv run python paper_trader.py                          # default settings
    uv run python paper_trader.py --balance 1000           # start with $1000
    uv run python paper_trader.py --max-positions 5        # max 5 open positions
    uv run python paper_trader.py --take-profit 35         # sell at +35%
    uv run python paper_trader.py --stop-loss 40           # cut at -40%

Reads signals from data/signals.jsonl (written by signal_scanner.py).
Writes trade log to data/trades.csv for analysis.
Writes a rolling portfolio summary to data/portfolio.json.

The two scripts are designed to run side by side in separate terminals:
  Terminal 1: uv run python signal_scanner.py
  Terminal 2: uv run python paper_trader.py
"""

from __future__ import annotations

import asyncio
import csv
import json
import signal
import sys
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import httpx
import structlog

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(30),
)

log = structlog.get_logger()

DATA_DIR = Path(__file__).parent / "data"
SIGNALS_FILE = DATA_DIR / "signals.jsonl"
TRADES_CSV = DATA_DIR / "trades.csv"
PORTFOLIO_FILE = DATA_DIR / "portfolio.json"

TRADE_CSV_FIELDS = [
    "trade_id", "mint", "name", "symbol", "platform",
    "entry_time", "entry_price", "position_size_usd",
    "exit_time", "exit_price", "exit_reason",
    "pnl_usd", "pnl_pct", "duration_seconds",
    "p_pump_at_entry", "p_rug_at_entry", "p_survive_at_entry",
    "exec_quality_at_entry", "score_at_entry",
    "mcap_at_entry", "liquidity_at_entry", "volume_24h_at_entry",
    "peak_price", "peak_pnl_pct", "trough_price", "trough_pnl_pct",
]


@dataclass
class Position:
    trade_id: int
    mint: str
    name: str
    symbol: str
    platform: str
    entry_time: datetime
    entry_price: float
    position_size_usd: float
    signal: dict
    peak_price: float = 0.0
    trough_price: float = float("inf")
    current_price: float = 0.0
    last_checked: datetime | None = None
    checks_without_data: int = 0

    @property
    def pnl_pct(self) -> float:
        if self.entry_price <= 0 or self.current_price <= 0:
            return 0.0
        return ((self.current_price - self.entry_price) / self.entry_price) * 100

    @property
    def pnl_usd(self) -> float:
        return self.position_size_usd * (self.pnl_pct / 100)

    @property
    def peak_pnl_pct(self) -> float:
        if self.entry_price <= 0 or self.peak_price <= 0:
            return 0.0
        return ((self.peak_price - self.entry_price) / self.entry_price) * 100

    @property
    def trough_pnl_pct(self) -> float:
        if self.entry_price <= 0 or self.trough_price <= 0 or self.trough_price == float("inf"):
            return 0.0
        return ((self.trough_price - self.entry_price) / self.entry_price) * 100

    @property
    def duration_seconds(self) -> float:
        if self.last_checked is None:
            return 0
        return (self.last_checked - self.entry_time).total_seconds()


@dataclass
class TraderConfig:
    starting_balance_usd: float = 500.0
    position_size_usd: float = 25.0
    max_open_positions: int = 3
    take_profit_pct: float = 30.0
    trailing_stop_pct: float = 15.0
    stop_loss_pct: float = 40.0
    max_hold_seconds: float = 3600.0
    min_score_to_enter: float = 0.001
    min_pump_prob: float = 0.15
    max_rug_prob: float = 0.92
    min_exec_quality: float = 0.30
    min_liquidity_usd: float = 5_000.0
    min_volume_24h: float = 1_000.0
    min_buys_5m: int = 5
    cooldown_per_mint_seconds: float = 1800.0
    price_check_interval: float = 15.0
    signal_poll_interval: float = 5.0


class PaperTrader:
    def __init__(self, config: TraderConfig):
        self.config = config
        self.balance = config.starting_balance_usd
        self.positions: dict[str, Position] = {}
        self.trade_count = 0
        self.total_pnl = 0.0
        self.wins = 0
        self.losses = 0
        self._signals_read_offset = 0
        self._cooldowns: dict[str, float] = {}
        self._http = httpx.AsyncClient(timeout=15)
        self._ensure_csv()
        self._load_open_positions()

    def _ensure_csv(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        if not TRADES_CSV.exists():
            with open(TRADES_CSV, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=TRADE_CSV_FIELDS)
                writer.writeheader()

    def _read_new_signals(self) -> list[dict]:
        if not SIGNALS_FILE.exists():
            return []
        with open(SIGNALS_FILE, "r") as f:
            f.seek(self._signals_read_offset)
            lines = f.readlines()
            self._signals_read_offset = f.tell()

        signals = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                signals.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return signals

    def _should_enter(self, signal: dict) -> tuple[bool, str]:
        mint = signal["mint"]
        now = datetime.now(timezone.utc).timestamp()
        cfg = self.config

        if mint in self.positions:
            return False, "already in position"

        if mint in self._cooldowns and (now - self._cooldowns[mint]) < cfg.cooldown_per_mint_seconds:
            return False, "cooldown"

        if len(self.positions) >= cfg.max_open_positions:
            return False, "max positions"

        if self.balance < cfg.position_size_usd:
            return False, "no balance"

        price = signal.get("price_usd", 0)
        if price <= 0:
            return False, "no price"

        p_pump = signal.get("p_pump", 0)
        p_rug = signal.get("p_rug", 1)
        exec_q = signal.get("exec_quality", 0)
        score = signal.get("risk_adj_score", 0)
        liq = signal.get("liquidity_usd", 0)
        vol = signal.get("volume_24h_usd", 0)
        buys = signal.get("buys_5m", 0)

        if p_pump < cfg.min_pump_prob:
            return False, f"pump {p_pump:.0%} < {cfg.min_pump_prob:.0%}"

        if p_rug > cfg.max_rug_prob:
            return False, f"rug risk {p_rug:.0%} > {cfg.max_rug_prob:.0%}"

        if exec_q < cfg.min_exec_quality:
            return False, f"exec {exec_q:.0%} < {cfg.min_exec_quality:.0%}"

        if score < cfg.min_score_to_enter:
            return False, f"score {score:.4f} < {cfg.min_score_to_enter}"

        if liq < cfg.min_liquidity_usd:
            return False, f"liq ${liq:,.0f} < ${cfg.min_liquidity_usd:,.0f}"

        if vol < cfg.min_volume_24h:
            return False, f"vol ${vol:,.0f} < ${cfg.min_volume_24h:,.0f}"

        if buys < cfg.min_buys_5m:
            return False, f"buys {buys} < {cfg.min_buys_5m}"

        return True, "GEM"

    def _open_position(self, signal: dict):
        self.trade_count += 1
        price = signal["price_usd"]
        size = min(self.config.position_size_usd, self.balance)

        pos = Position(
            trade_id=self.trade_count,
            mint=signal["mint"],
            name=signal.get("name", ""),
            symbol=signal.get("symbol", ""),
            platform=signal.get("platform", ""),
            entry_time=datetime.now(timezone.utc),
            entry_price=price,
            position_size_usd=size,
            signal=signal,
            peak_price=price,
            trough_price=price,
            current_price=price,
        )

        self.positions[signal["mint"]] = pos
        self.balance -= size

        name = pos.name or pos.mint[:12]
        print(f"\n  {'🟢':>4} OPEN #{pos.trade_id}  {name}")
        print(f"       Price: ${price:.10f}  Size: ${size:.2f}")
        print(f"       P(pump): {signal.get('p_pump', 0):.1%}  "
              f"P(survive): {signal.get('p_survive', 0):.1%}  "
              f"Score: {signal.get('risk_adj_score', 0):.4f}")

    async def _fetch_price(self, mint: str) -> float | None:
        url = f"https://api.dexscreener.com/tokens/v1/solana/{mint}"
        try:
            resp = await self._http.get(url)
            resp.raise_for_status()
            pairs = resp.json()
            if pairs and isinstance(pairs, list) and len(pairs) > 0:
                price_str = pairs[0].get("priceUsd")
                if price_str:
                    return float(price_str)
        except Exception:
            pass
        return None

    def _check_exit(self, pos: Position) -> tuple[bool, str]:
        pnl = pos.pnl_pct

        if pnl >= self.config.take_profit_pct:
            return True, f"take_profit ({pnl:+.1f}%)"

        if pnl <= -self.config.stop_loss_pct:
            return True, f"stop_loss ({pnl:+.1f}%)"

        if pos.peak_pnl_pct > 15 and pos.peak_price > 0:
            drop_from_peak = ((pos.peak_price - pos.current_price) / pos.peak_price) * 100
            if drop_from_peak >= self.config.trailing_stop_pct:
                return True, f"trailing_stop (peak {pos.peak_pnl_pct:+.1f}%, now {pnl:+.1f}%)"

        if pos.duration_seconds > self.config.max_hold_seconds:
            return True, f"max_hold_time ({pos.duration_seconds:.0f}s)"

        if pos.checks_without_data >= 5:
            return True, "no_price_data"

        return False, ""

    def _close_position(self, mint: str, reason: str):
        pos = self.positions.pop(mint)
        pnl_usd = pos.pnl_usd
        pnl_pct = pos.pnl_pct

        self.balance += pos.position_size_usd + pnl_usd
        self.total_pnl += pnl_usd

        if pnl_usd >= 0:
            self.wins += 1
            icon = "🟢"
        else:
            self.losses += 1
            icon = "🔴"

        self._cooldowns[mint] = datetime.now(timezone.utc).timestamp()

        name = pos.name or pos.mint[:12]
        print(f"\n  {icon:>4} CLOSE #{pos.trade_id}  {name}  [{reason}]")
        print(f"       Entry: ${pos.entry_price:.10f} → Exit: ${pos.current_price:.10f}")
        print(f"       PnL: ${pnl_usd:+.2f} ({pnl_pct:+.1f}%)  "
              f"Duration: {pos.duration_seconds:.0f}s  "
              f"Peak: {pos.peak_pnl_pct:+.1f}%")

        self._log_trade(pos, reason)

    def _log_trade(self, pos: Position, reason: str):
        row = {
            "trade_id": pos.trade_id,
            "mint": pos.mint,
            "name": pos.name,
            "symbol": pos.symbol,
            "platform": pos.platform,
            "entry_time": pos.entry_time.isoformat(),
            "entry_price": pos.entry_price,
            "position_size_usd": pos.position_size_usd,
            "exit_time": datetime.now(timezone.utc).isoformat(),
            "exit_price": pos.current_price,
            "exit_reason": reason,
            "pnl_usd": round(pos.pnl_usd, 4),
            "pnl_pct": round(pos.pnl_pct, 4),
            "duration_seconds": round(pos.duration_seconds, 1),
            "p_pump_at_entry": pos.signal.get("p_pump", 0),
            "p_rug_at_entry": pos.signal.get("p_rug", 0),
            "p_survive_at_entry": pos.signal.get("p_survive", 0),
            "exec_quality_at_entry": pos.signal.get("exec_quality", 0),
            "score_at_entry": pos.signal.get("risk_adj_score", 0),
            "mcap_at_entry": pos.signal.get("mcap_usd", 0),
            "liquidity_at_entry": pos.signal.get("liquidity_usd", 0),
            "volume_24h_at_entry": pos.signal.get("volume_24h_usd", 0),
            "peak_price": pos.peak_price,
            "peak_pnl_pct": round(pos.peak_pnl_pct, 4),
            "trough_price": pos.trough_price if pos.trough_price != float("inf") else 0,
            "trough_pnl_pct": round(pos.trough_pnl_pct, 4),
        }

        with open(TRADES_CSV, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=TRADE_CSV_FIELDS)
            writer.writerow(row)

    def _save_open_positions(self):
        """Save open positions to a recovery file so data survives crashes."""
        recovery_path = DATA_DIR / "open_positions.jsonl"
        with open(recovery_path, "w") as f:
            for pos in self.positions.values():
                record = {
                    "trade_id": pos.trade_id,
                    "mint": pos.mint,
                    "name": pos.name,
                    "symbol": pos.symbol,
                    "platform": pos.platform,
                    "entry_time": pos.entry_time.isoformat(),
                    "entry_price": pos.entry_price,
                    "position_size_usd": pos.position_size_usd,
                    "current_price": pos.current_price,
                    "peak_price": pos.peak_price,
                    "trough_price": pos.trough_price if pos.trough_price != float("inf") else 0,
                    "signal": pos.signal,
                }
                f.write(json.dumps(record) + "\n")

    def _load_open_positions(self):
        """Restore open positions from recovery file (survives restarts)."""
        recovery_path = DATA_DIR / "open_positions.jsonl"
        if not recovery_path.exists():
            return

        restored = 0
        with open(recovery_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    mint = r["mint"]
                    if mint in self.positions:
                        continue
                    pos = Position(
                        trade_id=r["trade_id"],
                        mint=mint,
                        name=r.get("name", ""),
                        symbol=r.get("symbol", ""),
                        platform=r.get("platform", ""),
                        entry_time=datetime.fromisoformat(r["entry_time"]),
                        entry_price=r["entry_price"],
                        position_size_usd=r["position_size_usd"],
                        signal=r.get("signal", {}),
                        peak_price=r.get("peak_price", r["entry_price"]),
                        trough_price=r.get("trough_price", r["entry_price"]) or r["entry_price"],
                        current_price=r.get("current_price", r["entry_price"]),
                    )
                    self.positions[mint] = pos
                    self.balance -= pos.position_size_usd
                    self.trade_count = max(self.trade_count, pos.trade_id)
                    restored += 1
                except (json.JSONDecodeError, KeyError):
                    continue

        if restored:
            print(f"  Restored {restored} open positions from previous session", flush=True)

    def _save_portfolio(self):
        open_positions = []
        for pos in self.positions.values():
            open_positions.append({
                "trade_id": pos.trade_id,
                "mint": pos.mint,
                "name": pos.name,
                "entry_price": pos.entry_price,
                "current_price": pos.current_price,
                "pnl_pct": round(pos.pnl_pct, 2),
                "pnl_usd": round(pos.pnl_usd, 2),
                "duration_s": round(pos.duration_seconds, 0),
                "peak_pnl_pct": round(pos.peak_pnl_pct, 2),
            })

        total_trades = self.wins + self.losses
        portfolio = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "balance_usd": round(self.balance, 2),
            "open_positions": len(self.positions),
            "unrealized_pnl": round(sum(p.pnl_usd for p in self.positions.values()), 2),
            "total_equity": round(
                self.balance + sum(p.position_size_usd + p.pnl_usd for p in self.positions.values()), 2
            ),
            "total_trades": total_trades,
            "wins": self.wins,
            "losses": self.losses,
            "win_rate": round(self.wins / total_trades * 100, 1) if total_trades > 0 else 0,
            "total_realized_pnl": round(self.total_pnl, 2),
            "positions": open_positions,
        }

        with open(PORTFOLIO_FILE, "w") as f:
            json.dump(portfolio, f, indent=2)

    def _print_status(self):
        total_trades = self.wins + self.losses
        wr = (self.wins / total_trades * 100) if total_trades > 0 else 0
        unrealized = sum(p.pnl_usd for p in self.positions.values())
        equity = self.balance + sum(
            p.position_size_usd + p.pnl_usd for p in self.positions.values()
        )

        print(f"\n  {'─' * 60}")
        print(f"  PORTFOLIO  Balance: ${self.balance:.2f}  "
              f"Equity: ${equity:.2f}  "
              f"Unrealized: ${unrealized:+.2f}")
        print(f"  Trades: {total_trades}  "
              f"W/L: {self.wins}/{self.losses}  "
              f"WinRate: {wr:.0f}%  "
              f"Realized PnL: ${self.total_pnl:+.2f}")

        if self.positions:
            print(f"  Open positions ({len(self.positions)}):")
            for pos in sorted(self.positions.values(), key=lambda p: p.pnl_pct, reverse=True):
                name = pos.name or pos.mint[:12]
                dur_m = pos.duration_seconds / 60
                print(f"    #{pos.trade_id:3d} {name:20s}  "
                      f"{pos.pnl_pct:+6.1f}%  ${pos.pnl_usd:+6.2f}  "
                      f"{dur_m:.0f}m  peak:{pos.peak_pnl_pct:+.0f}%")
        print(f"  {'─' * 60}")

    async def process_signals(self):
        signals = self._read_new_signals()
        if not signals:
            return

        entered = 0
        skipped = 0
        for signal in signals:
            ok, reason = self._should_enter(signal)
            if ok:
                self._open_position(signal)
                entered += 1
            else:
                skipped += 1

        if skipped and not entered:
            name_sample = signals[0].get("name", signals[0].get("mint", "")[:12])
            print(f"\n       Reviewed {len(signals)} signals, none met gem criteria. Waiting...", flush=True)
        elif entered:
            print(f"\n       {entered} gem(s) entered, {skipped} skipped", flush=True)

    async def monitor_positions(self):
        if not self.positions:
            return

        mints = list(self.positions.keys())
        for mint in mints:
            if mint not in self.positions:
                continue
            pos = self.positions[mint]

            price = await self._fetch_price(mint)
            if price is None:
                pos.checks_without_data += 1
            else:
                pos.checks_without_data = 0
                pos.current_price = price
                pos.last_checked = datetime.now(timezone.utc)
                if price > pos.peak_price:
                    pos.peak_price = price
                if price < pos.trough_price:
                    pos.trough_price = price

            should_exit, reason = self._check_exit(pos)
            if should_exit:
                self._close_position(mint, reason)

            await asyncio.sleep(0.4)

    def _shutdown(self):
        print("\n\n  Shutting down — closing all positions at current prices...", flush=True)
        mints = list(self.positions.keys())
        for mint in mints:
            self._close_position(mint, "shutdown")
        self._print_status()
        self._save_portfolio()
        recovery_path = DATA_DIR / "open_positions.jsonl"
        if recovery_path.exists():
            recovery_path.unlink()
        print("  Final state saved.", flush=True)

    async def run(self):
        cfg = self.config
        print(f"\n  {'═' * 60}", flush=True)
        print(f"  PAPER TRADER — GEM-ONLY MODE", flush=True)
        print(f"  {'─' * 60}", flush=True)
        print(f"  Capital:  ${cfg.starting_balance_usd:.2f}  |  "
              f"Size: ${cfg.position_size_usd:.2f}  |  "
              f"Max positions: {cfg.max_open_positions}", flush=True)
        print(f"  TP: +{cfg.take_profit_pct:.0f}%  |  "
              f"SL: -{cfg.stop_loss_pct:.0f}%  |  "
              f"Trailing: -{cfg.trailing_stop_pct:.0f}% from peak", flush=True)
        print(f"  {'─' * 60}", flush=True)
        print(f"  GEM CRITERIA (ALL must pass):", flush=True)
        print(f"    P(pump) >= {cfg.min_pump_prob:.0%}", flush=True)
        print(f"    P(rug)  <= {cfg.max_rug_prob:.0%}", flush=True)
        print(f"    Exec    >= {cfg.min_exec_quality:.0%}", flush=True)
        print(f"    Score   >= {cfg.min_score_to_enter}", flush=True)
        print(f"    Liq     >= ${cfg.min_liquidity_usd:,.0f}", flush=True)
        print(f"    Vol24h  >= ${cfg.min_volume_24h:,.0f}", flush=True)
        print(f"    Buys5m  >= {cfg.min_buys_5m}", flush=True)
        print(f"  {'─' * 60}", flush=True)
        print(f"  Strategy: WAIT for gem signals. No rush. Quality > quantity.", flush=True)
        print(f"  {'═' * 60}\n", flush=True)

        loop = asyncio.get_event_loop()
        stop_event = asyncio.Event()

        def _handle_signal():
            stop_event.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, _handle_signal)

        status_counter = 0

        try:
            while not stop_event.is_set():
                await self.process_signals()
                await self.monitor_positions()

                status_counter += 1
                if status_counter % 4 == 0:
                    self._print_status()
                    self._save_portfolio()
                    self._save_open_positions()

                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=self.config.price_check_interval)
                except asyncio.TimeoutError:
                    pass

        finally:
            self._shutdown()
            await self._http.aclose()


def main():
    config = TraderConfig()

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--balance" and i + 1 < len(args):
            config.starting_balance_usd = float(args[i + 1])
            i += 2
        elif args[i] == "--position-size" and i + 1 < len(args):
            config.position_size_usd = float(args[i + 1])
            i += 2
        elif args[i] == "--max-positions" and i + 1 < len(args):
            config.max_open_positions = int(args[i + 1])
            i += 2
        elif args[i] == "--take-profit" and i + 1 < len(args):
            config.take_profit_pct = float(args[i + 1])
            i += 2
        elif args[i] == "--stop-loss" and i + 1 < len(args):
            config.stop_loss_pct = float(args[i + 1])
            i += 2
        elif args[i] == "--trailing-stop" and i + 1 < len(args):
            config.trailing_stop_pct = float(args[i + 1])
            i += 2
        elif args[i] == "--max-hold" and i + 1 < len(args):
            config.max_hold_seconds = float(args[i + 1])
            i += 2
        else:
            i += 1

    trader = PaperTrader(config)
    asyncio.run(trader.run())


if __name__ == "__main__":
    main()
