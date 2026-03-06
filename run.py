"""Solana Memecoin Gem Hunter — unified scanner + paper trader.

Usage:
    uv run python run.py
    uv run python run.py --balance 1000 --interval 45

One script. One terminal. Scans the market, waits for gems, trades them.
Press Ctrl+C to stop gracefully.
"""

from __future__ import annotations

import asyncio
import csv
import json
import os
import signal
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx
import structlog

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

structlog.configure(
    processors=[
        structlog.processors.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(40),  # WARNING+
)

from src.pipeline import ScanPipeline, ScoredToken
from src.utils.config import Settings

# ── paths ────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent / "data"
SIGNALS_FILE = DATA_DIR / "signals.jsonl"
TRADES_CSV = DATA_DIR / "trades.csv"
PORTFOLIO_FILE = DATA_DIR / "portfolio.json"
RECOVERY_FILE = DATA_DIR / "open_positions.jsonl"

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

# ── gem thresholds ───────────────────────────────────────────────────────────

GEM_MIN_PUMP = 0.15
GEM_MAX_RUG = 0.92
GEM_MIN_EXEC = 0.30
GEM_MIN_SCORE = 0.001
GEM_MIN_LIQ = 5_000.0
GEM_MIN_VOL = 1_000.0
GEM_MIN_BUYS = 5

MIN_AGE_HOURS = 5

# scanner pass-through thresholds (looser — writes all decent signals to file)
SCAN_MIN_PUMP = 0.05
SCAN_MAX_RUG = 0.95

# ── pretty output ────────────────────────────────────────────────────────────

W = 76  # output width

CYAN = "\033[96m"
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
MAGENTA = "\033[95m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"

if not sys.stdout.isatty():
    CYAN = GREEN = RED = YELLOW = MAGENTA = BOLD = DIM = RESET = ""


def out(*args, **kwargs):
    print(*args, **kwargs, flush=True)


def line(ch="─"):
    return ch * W


def hline():
    out(f"  {DIM}{line()}{RESET}")


def dline():
    out(f"  {CYAN}{line('═')}{RESET}")


def header(text: str):
    dline()
    out(f"  {BOLD}{CYAN}{text}{RESET}")
    dline()


def ts() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S UTC")


def fmt_pct(v: float) -> str:
    return f"{v:+.1f}%" if v else "0.0%"


def fmt_usd(v: float) -> str:
    if abs(v) >= 1_000_000:
        return f"${v / 1_000_000:.1f}M"
    if abs(v) >= 1_000:
        return f"${v / 1_000:.1f}K"
    return f"${v:,.0f}"


# ── gem detection ────────────────────────────────────────────────────────────


def is_gem_signal(sig: dict) -> bool:
    return (
        sig.get("p_pump", 0) >= GEM_MIN_PUMP
        and sig.get("p_rug", 1) <= GEM_MAX_RUG
        and sig.get("exec_quality", 0) >= GEM_MIN_EXEC
        and sig.get("risk_adj_score", 0) >= GEM_MIN_SCORE
        and sig.get("liquidity_usd", 0) >= GEM_MIN_LIQ
        and sig.get("volume_24h_usd", 0) >= GEM_MIN_VOL
        and sig.get("buys_5m", 0) >= GEM_MIN_BUYS
    )


def is_gem_scored(s: ScoredToken) -> bool:
    p = s.prediction
    l = s.launch
    return (
        p.p_pump >= GEM_MIN_PUMP
        and p.p_rug <= GEM_MAX_RUG
        and p.exec_quality >= GEM_MIN_EXEC
        and p.risk_adjusted_score >= GEM_MIN_SCORE
        and (l.liquidity_usd or 0) >= GEM_MIN_LIQ
    )


# ── position ─────────────────────────────────────────────────────────────────


@dataclass
class Position:
    trade_id: int
    mint: str
    name: str
    symbol: str
    platform: str
    entry_time: datetime
    entry_price: float
    size_usd: float
    signal: dict
    peak_price: float = 0.0
    trough_price: float = 0.0
    current_price: float = 0.0
    last_checked: datetime | None = None
    checks_no_data: int = 0

    @property
    def pnl_pct(self) -> float:
        if self.entry_price <= 0 or self.current_price <= 0:
            return 0.0
        return ((self.current_price - self.entry_price) / self.entry_price) * 100

    @property
    def pnl_usd(self) -> float:
        return self.size_usd * (self.pnl_pct / 100)

    @property
    def peak_pnl_pct(self) -> float:
        if self.entry_price <= 0 or self.peak_price <= 0:
            return 0.0
        return ((self.peak_price - self.entry_price) / self.entry_price) * 100

    @property
    def trough_pnl_pct(self) -> float:
        if self.entry_price <= 0 or self.trough_price <= 0:
            return 0.0
        return ((self.trough_price - self.entry_price) / self.entry_price) * 100

    @property
    def dur_s(self) -> float:
        if self.last_checked is None:
            return 0
        return (self.last_checked - self.entry_time).total_seconds()


# ── config ───────────────────────────────────────────────────────────────────


@dataclass
class Config:
    balance_usd: float = 500.0
    position_size_usd: float = 25.0
    max_positions: int = 3
    tp_pct: float = 30.0
    sl_pct: float = 40.0
    trailing_pct: float = 15.0
    max_hold_s: float = 3600.0
    scan_interval_s: int = 60
    scan_max_tokens: int = 50
    price_check_s: float = 15.0
    cooldown_s: float = 1800.0


# ── the unified engine ───────────────────────────────────────────────────────


class GemHunter:
    def __init__(self, cfg: Config, settings: Settings):
        self.cfg = cfg
        self.balance = cfg.balance_usd
        self.positions: dict[str, Position] = {}
        self.trade_count = 0
        self.total_pnl = 0.0
        self.wins = 0
        self.losses = 0
        self.total_scanned = 0
        self.total_gems_found = 0
        self.scan_cycle = 0
        self._cooldowns: dict[str, float] = {}
        self._signals_offset = 0
        self._http = httpx.AsyncClient(timeout=15)
        self._pipeline = ScanPipeline(settings, min_age_hours=MIN_AGE_HOURS)
        self._stop = asyncio.Event()
        self._ensure_csv()
        self._load_positions()

    # ── data files ───────────────────────────────────────────────────────

    def _ensure_csv(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        if not TRADES_CSV.exists():
            with open(TRADES_CSV, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=TRADE_CSV_FIELDS).writeheader()

    def _load_positions(self):
        if not RECOVERY_FILE.exists():
            return
        restored = 0
        with open(RECOVERY_FILE) as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    r = json.loads(raw)
                    mint = r["mint"]
                    if mint in self.positions:
                        continue
                    pos = Position(
                        trade_id=r["trade_id"], mint=mint,
                        name=r.get("name", ""), symbol=r.get("symbol", ""),
                        platform=r.get("platform", ""),
                        entry_time=datetime.fromisoformat(r["entry_time"]),
                        entry_price=r["entry_price"],
                        size_usd=r["position_size_usd"],
                        signal=r.get("signal", {}),
                        peak_price=r.get("peak_price", r["entry_price"]),
                        trough_price=r.get("trough_price", r["entry_price"]) or r["entry_price"],
                        current_price=r.get("current_price", r["entry_price"]),
                    )
                    self.positions[mint] = pos
                    self.balance -= pos.size_usd
                    self.trade_count = max(self.trade_count, pos.trade_id)
                    restored += 1
                except (json.JSONDecodeError, KeyError):
                    continue
        if restored:
            out(f"  {YELLOW}Restored {restored} position(s) from previous session{RESET}")

    def _save_positions(self):
        with open(RECOVERY_FILE, "w") as f:
            for pos in self.positions.values():
                json.dump({
                    "trade_id": pos.trade_id, "mint": pos.mint,
                    "name": pos.name, "symbol": pos.symbol,
                    "platform": pos.platform,
                    "entry_time": pos.entry_time.isoformat(),
                    "entry_price": pos.entry_price,
                    "position_size_usd": pos.size_usd,
                    "current_price": pos.current_price,
                    "peak_price": pos.peak_price,
                    "trough_price": pos.trough_price,
                    "signal": pos.signal,
                }, f)
                f.write("\n")

    def _save_portfolio(self):
        total = self.wins + self.losses
        wr = (self.wins / total * 100) if total else 0
        portfolio = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "balance_usd": round(self.balance, 2),
            "open_positions": len(self.positions),
            "unrealized_pnl": round(sum(p.pnl_usd for p in self.positions.values()), 2),
            "total_equity": round(self._equity(), 2),
            "total_trades": total, "wins": self.wins, "losses": self.losses,
            "win_rate": round(wr, 1),
            "total_realized_pnl": round(self.total_pnl, 2),
            "total_scanned": self.total_scanned,
            "total_gems_found": self.total_gems_found,
            "positions": [
                {"trade_id": p.trade_id, "mint": p.mint, "name": p.name,
                 "pnl_pct": round(p.pnl_pct, 2), "pnl_usd": round(p.pnl_usd, 2)}
                for p in self.positions.values()
            ],
        }
        with open(PORTFOLIO_FILE, "w") as f:
            json.dump(portfolio, f, indent=2)

    def _equity(self) -> float:
        return self.balance + sum(p.size_usd + p.pnl_usd for p in self.positions.values())

    # ── scanning ─────────────────────────────────────────────────────────

    def _scored_to_signal(self, s: ScoredToken) -> dict:
        p = s.prediction
        l = s.launch
        return {
            "ts": datetime.now(timezone.utc).isoformat(),
            "mint": l.mint_address, "name": l.name or "", "symbol": l.symbol or "",
            "platform": l.platform.value, "dex_id": l.dex_id or "",
            "price_usd": l.price_usd or 0, "mcap_usd": l.market_cap_usd or 0,
            "liquidity_usd": l.liquidity_usd or 0,
            "volume_24h_usd": l.volume_24h_usd or 0,
            "volume_5m": l.volume_5m, "buys_5m": l.buys_5m, "sells_5m": l.sells_5m,
            "price_change_5m": l.price_change_5m, "price_change_1h": l.price_change_1h,
            "p_rug": round(p.p_rug, 4), "p_pump": round(p.p_pump, 4),
            "p_survive": round(p.p_survive, 4), "exec_quality": round(p.exec_quality, 4),
            "regime_mult": round(p.regime_mult, 4),
            "composite_score": round(p.composite_score, 6),
            "risk_adj_score": round(p.risk_adjusted_score, 6),
            "is_gem": is_gem_scored(s),
        }

    def _write_signals(self, candidates: list[ScoredToken]):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(SIGNALS_FILE, "a") as f:
            for s in candidates:
                f.write(json.dumps(self._scored_to_signal(s)) + "\n")

    async def _scan_loop(self):
        while not self._stop.is_set():
            self.scan_cycle += 1
            try:
                scored = await self._pipeline.scan_once(max_tokens=self.cfg.scan_max_tokens)
                candidates = [
                    s for s in scored
                    if s.prediction.p_pump >= SCAN_MIN_PUMP
                    and s.prediction.p_rug < SCAN_MAX_RUG
                    and s.prediction.exec_quality > 0
                    and s.prediction.risk_adjusted_score > 0
                ]
                candidates.sort(key=lambda s: s.prediction.risk_adjusted_score, reverse=True)

                gems = [s for s in candidates if is_gem_scored(s)]
                self.total_scanned += len(scored)
                self.total_gems_found += len(gems)

                self._print_scan(scored, candidates, gems)

                if candidates:
                    self._write_signals(candidates)

            except Exception as e:
                out(f"\n  {RED}Scan error: {e}{RESET}")

            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.cfg.scan_interval_s)
                break
            except asyncio.TimeoutError:
                pass

    def _print_scan(self, scored: list[ScoredToken], candidates: list[ScoredToken], gems: list[ScoredToken]):
        rejected = len(scored) - len(candidates)
        out()
        header(f"  SCAN #{self.scan_cycle}  {ts()}  |  {len(scored)} scanned  {len(candidates)} signals  {rejected} rejected")

        if gems:
            out(f"\n  {BOLD}{MAGENTA}  ★★★  {len(gems)} GEM(S) FOUND  ★★★{RESET}")

        for i, s in enumerate(candidates[:10], 1):
            p = s.prediction
            l = s.launch
            name = (l.name or l.symbol or l.mint_address[:12])[:28]
            gem_flag = f"  {MAGENTA}★ GEM{RESET}" if is_gem_scored(s) else ""
            risk_color = GREEN if p.p_rug < 0.4 else (YELLOW if p.p_rug < 0.7 else RED)
            pump_color = GREEN if p.p_pump > 0.3 else (YELLOW if p.p_pump > 0.1 else DIM)

            out(f"\n  {BOLD}{i:2d}. {name}{RESET}{gem_flag}")
            out(f"      {DIM}{l.mint_address[:20]}...{RESET}")
            out(f"      Price ${l.price_usd or 0:.10f}  "
                f"MCap {fmt_usd(l.market_cap_usd or 0)}  "
                f"Liq {fmt_usd(l.liquidity_usd or 0)}")

            pump_bar = _bar(p.p_pump)
            safe_bar = _bar(1 - p.p_rug)
            out(f"      Pump  {pump_color}{pump_bar} {p.p_pump:5.1%}{RESET}  "
                f"Safe  {risk_color}{safe_bar} {p.p_survive:5.1%}{RESET}  "
                f"Score {BOLD}{p.risk_adjusted_score:.4f}{RESET}")

        if not candidates:
            out(f"\n  {DIM}  No viable signals this cycle. Watching...{RESET}")

        out()

    # ── trading ──────────────────────────────────────────────────────────

    def _read_new_signals(self) -> list[dict]:
        if not SIGNALS_FILE.exists():
            return []
        with open(SIGNALS_FILE) as f:
            f.seek(self._signals_offset)
            lines = f.readlines()
            self._signals_offset = f.tell()
        signals = []
        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            try:
                signals.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
        return signals

    def _should_enter(self, sig: dict) -> tuple[bool, str]:
        mint = sig["mint"]
        now = datetime.now(timezone.utc).timestamp()

        if mint in self.positions:
            return False, "held"
        if mint in self._cooldowns and (now - self._cooldowns[mint]) < self.cfg.cooldown_s:
            return False, "cooldown"
        if len(self.positions) >= self.cfg.max_positions:
            return False, "full"
        if self.balance < self.cfg.position_size_usd:
            return False, "broke"

        price = sig.get("price_usd", 0)
        if price <= 0:
            return False, "no price"
        if sig.get("p_pump", 0) < GEM_MIN_PUMP:
            return False, "pump low"
        if sig.get("p_rug", 1) > GEM_MAX_RUG:
            return False, "risky"
        if sig.get("exec_quality", 0) < GEM_MIN_EXEC:
            return False, "exec low"
        if sig.get("risk_adj_score", 0) < GEM_MIN_SCORE:
            return False, "score low"
        if sig.get("liquidity_usd", 0) < GEM_MIN_LIQ:
            return False, "liq low"
        if sig.get("volume_24h_usd", 0) < GEM_MIN_VOL:
            return False, "vol low"
        if sig.get("buys_5m", 0) < GEM_MIN_BUYS:
            return False, "buys low"

        return True, "GEM"

    def _open(self, sig: dict):
        self.trade_count += 1
        price = sig["price_usd"]
        size = min(self.cfg.position_size_usd, self.balance)
        pos = Position(
            trade_id=self.trade_count, mint=sig["mint"],
            name=sig.get("name", ""), symbol=sig.get("symbol", ""),
            platform=sig.get("platform", ""),
            entry_time=datetime.now(timezone.utc),
            entry_price=price, size_usd=size, signal=sig,
            peak_price=price, trough_price=price, current_price=price,
        )
        self.positions[sig["mint"]] = pos
        self.balance -= size
        name = pos.name or pos.mint[:12]
        out(f"\n  {GREEN}{BOLD}  ▶ OPEN #{pos.trade_id}  {name}{RESET}")
        out(f"    Price: ${price:.10f}  Size: ${size:.2f}")
        out(f"    P(pump): {sig.get('p_pump', 0):.0%}  "
            f"P(survive): {sig.get('p_survive', 0):.0%}  "
            f"Score: {sig.get('risk_adj_score', 0):.4f}")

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
        if pnl >= self.cfg.tp_pct:
            return True, f"TAKE PROFIT {pnl:+.1f}%"
        if pnl <= -self.cfg.sl_pct:
            return True, f"STOP LOSS {pnl:+.1f}%"
        if pos.peak_pnl_pct > 15 and pos.peak_price > 0:
            drop = ((pos.peak_price - pos.current_price) / pos.peak_price) * 100
            if drop >= self.cfg.trailing_pct:
                return True, f"TRAILING (peak {pos.peak_pnl_pct:+.1f}%, now {pnl:+.1f}%)"
        if pos.dur_s > self.cfg.max_hold_s:
            return True, f"TIME OUT ({pos.dur_s:.0f}s)"
        if pos.checks_no_data >= 5:
            return True, "NO DATA"
        return False, ""

    def _close(self, mint: str, reason: str):
        pos = self.positions.pop(mint)
        pnl_usd = pos.pnl_usd
        pnl_pct = pos.pnl_pct
        self.balance += pos.size_usd + pnl_usd
        self.total_pnl += pnl_usd

        if pnl_usd >= 0:
            self.wins += 1
            color = GREEN
            icon = "✓"
        else:
            self.losses += 1
            color = RED
            icon = "✗"

        self._cooldowns[mint] = datetime.now(timezone.utc).timestamp()
        name = pos.name or pos.mint[:12]
        out(f"\n  {color}{BOLD}  {icon} CLOSE #{pos.trade_id}  {name}  [{reason}]{RESET}")
        out(f"    ${pos.entry_price:.10f} → ${pos.current_price:.10f}")
        out(f"    PnL: {color}${pnl_usd:+.2f} ({pnl_pct:+.1f}%){RESET}  "
            f"Duration: {pos.dur_s:.0f}s  Peak: {pos.peak_pnl_pct:+.1f}%")

        self._log_trade(pos, reason)

    def _log_trade(self, pos: Position, reason: str):
        row = {
            "trade_id": pos.trade_id, "mint": pos.mint,
            "name": pos.name, "symbol": pos.symbol, "platform": pos.platform,
            "entry_time": pos.entry_time.isoformat(),
            "entry_price": pos.entry_price, "position_size_usd": pos.size_usd,
            "exit_time": datetime.now(timezone.utc).isoformat(),
            "exit_price": pos.current_price, "exit_reason": reason,
            "pnl_usd": round(pos.pnl_usd, 4), "pnl_pct": round(pos.pnl_pct, 4),
            "duration_seconds": round(pos.dur_s, 1),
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
            "trough_price": pos.trough_price,
            "trough_pnl_pct": round(pos.trough_pnl_pct, 4),
        }
        with open(TRADES_CSV, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=TRADE_CSV_FIELDS).writerow(row)

    async def _trade_loop(self):
        tick = 0
        while not self._stop.is_set():
            signals = self._read_new_signals()
            entered = 0
            for sig in signals:
                ok, _ = self._should_enter(sig)
                if ok:
                    self._open(sig)
                    entered += 1
            if signals and not entered:
                out(f"  {DIM}  [{ts()}] Reviewed {len(signals)} signals — none pass gem filter. Watching...{RESET}")

            if self.positions:
                for mint in list(self.positions):
                    if mint not in self.positions:
                        continue
                    pos = self.positions[mint]
                    price = await self._fetch_price(mint)
                    if price is None:
                        pos.checks_no_data += 1
                    else:
                        pos.checks_no_data = 0
                        pos.current_price = price
                        pos.last_checked = datetime.now(timezone.utc)
                        if price > pos.peak_price:
                            pos.peak_price = price
                        if price < pos.trough_price:
                            pos.trough_price = price
                    should_exit, reason = self._check_exit(pos)
                    if should_exit:
                        self._close(mint, reason)
                    await asyncio.sleep(0.4)

            tick += 1
            if tick % 4 == 0:
                self._print_dashboard()
                self._save_portfolio()
                self._save_positions()

            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.cfg.price_check_s)
                break
            except asyncio.TimeoutError:
                pass

    # ── dashboard ────────────────────────────────────────────────────────

    def _print_dashboard(self):
        total = self.wins + self.losses
        wr = (self.wins / total * 100) if total else 0
        unrealized = sum(p.pnl_usd for p in self.positions.values())
        equity = self._equity()
        pnl_color = GREEN if self.total_pnl >= 0 else RED
        eq_color = GREEN if equity >= self.cfg.balance_usd else RED

        out()
        hline()
        out(f"  {BOLD}DASHBOARD{RESET}  {DIM}{ts()}{RESET}")
        hline()
        out(f"  Balance: {BOLD}${self.balance:.2f}{RESET}  "
            f"Equity: {eq_color}{BOLD}${equity:.2f}{RESET}  "
            f"Unrealized: ${unrealized:+.2f}")
        out(f"  Trades: {total}  "
            f"W/L: {GREEN}{self.wins}{RESET}/{RED}{self.losses}{RESET}  "
            f"WR: {wr:.0f}%  "
            f"Realized: {pnl_color}{BOLD}${self.total_pnl:+.2f}{RESET}")
        out(f"  Scanned: {self.total_scanned} tokens over {self.scan_cycle} cycles  "
            f"Gems found: {MAGENTA}{self.total_gems_found}{RESET}")

        if self.positions:
            out(f"\n  {BOLD}Open ({len(self.positions)}/{self.cfg.max_positions}):{RESET}")
            for pos in sorted(self.positions.values(), key=lambda p: p.pnl_pct, reverse=True):
                name = (pos.name or pos.mint[:12])[:22]
                dur_m = pos.dur_s / 60
                c = GREEN if pos.pnl_pct >= 0 else RED
                out(f"    #{pos.trade_id:3d} {name:22s}  "
                    f"{c}{pos.pnl_pct:+6.1f}%  ${pos.pnl_usd:+7.2f}{RESET}  "
                    f"{dur_m:.0f}m  peak:{pos.peak_pnl_pct:+.0f}%")
        else:
            out(f"\n  {DIM}  No open positions. Waiting for gems...{RESET}")

        hline()

    # ── lifecycle ────────────────────────────────────────────────────────

    def _shutdown(self):
        out(f"\n  {YELLOW}{BOLD}Shutting down — closing all positions...{RESET}")
        for mint in list(self.positions):
            self._close(mint, "SHUTDOWN")
        self._print_dashboard()
        self._save_portfolio()
        if RECOVERY_FILE.exists():
            RECOVERY_FILE.unlink()
        out(f"  {GREEN}Saved to {TRADES_CSV.name} + {PORTFOLIO_FILE.name}. Goodbye.{RESET}\n")

    async def run(self):
        self._print_banner()

        loop = asyncio.get_event_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, lambda: self._stop.set())

        try:
            await asyncio.gather(self._scan_loop(), self._trade_loop())
        finally:
            self._shutdown()
            await self._http.aclose()
            await self._pipeline.close()

    def _print_banner(self):
        cfg = self.cfg
        out()
        out(f"  {CYAN}{BOLD}")
        out(f"    ┌─────────────────────────────────────────────────────────────────┐")
        out(f"    │         SOLANA  MEMECOIN  GEM  HUNTER                          │")
        out(f"    │         Scanner + Paper Trader                                 │")
        out(f"    └─────────────────────────────────────────────────────────────────┘{RESET}")
        out()
        out(f"  {BOLD}Capital{RESET}    ${cfg.balance_usd:.0f}  |  ${cfg.position_size_usd:.0f}/trade  |  max {cfg.max_positions} positions")
        out(f"  {BOLD}Exits{RESET}      TP +{cfg.tp_pct:.0f}%  |  SL -{cfg.sl_pct:.0f}%  |  Trail -{cfg.trailing_pct:.0f}% from peak")
        out(f"  {BOLD}Scanner{RESET}    every {cfg.scan_interval_s}s  |  up to {cfg.scan_max_tokens} tokens/cycle")
        out()
        out(f"  {BOLD}Filters{RESET}")
        out(f"    Min age: {MIN_AGE_HOURS}h (younger coins skipped entirely)")
        out(f"  {BOLD}Gem Criteria{RESET} {DIM}(ALL must pass){RESET}")
        out(f"    P(pump) >= {GEM_MIN_PUMP:.0%}    P(rug) <= {GEM_MAX_RUG:.0%}    Exec >= {GEM_MIN_EXEC:.0%}")
        out(f"    Score >= {GEM_MIN_SCORE}   Liq >= {fmt_usd(GEM_MIN_LIQ)}   Vol >= {fmt_usd(GEM_MIN_VOL)}   Buys5m >= {GEM_MIN_BUYS}")
        out()
        out(f"  {DIM}Logs: {TRADES_CSV}  |  {PORTFOLIO_FILE}{RESET}")
        out(f"  {DIM}Press Ctrl+C to stop{RESET}")
        out()


# ── helpers ──────────────────────────────────────────────────────────────────


def _bar(v: float, width: int = 12) -> str:
    v = max(0, min(1, v))
    filled = int(v * width)
    return f"[{'█' * filled}{'░' * (width - filled)}]"


# ── main ─────────────────────────────────────────────────────────────────────


def main():
    cfg = Config()
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        key = args[i]
        val = args[i + 1] if i + 1 < len(args) else None
        if key == "--balance" and val:
            cfg.balance_usd = float(val); i += 2
        elif key == "--position-size" and val:
            cfg.position_size_usd = float(val); i += 2
        elif key == "--max-positions" and val:
            cfg.max_positions = int(val); i += 2
        elif key == "--take-profit" and val:
            cfg.tp_pct = float(val); i += 2
        elif key == "--stop-loss" and val:
            cfg.sl_pct = float(val); i += 2
        elif key == "--trailing-stop" and val:
            cfg.trailing_pct = float(val); i += 2
        elif key == "--interval" and val:
            cfg.scan_interval_s = int(val); i += 2
        elif key == "--tokens" and val:
            cfg.scan_max_tokens = int(val); i += 2
        else:
            i += 1

    settings = Settings.load()
    missing = settings.validate()
    if missing:
        out(f"  {RED}Missing API keys: {', '.join(missing)}{RESET}")
        out(f"  Set them in .env file.")
        return

    hunter = GemHunter(cfg, settings)
    asyncio.run(hunter.run())


if __name__ == "__main__":
    main()
