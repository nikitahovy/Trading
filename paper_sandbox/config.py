"""Configuration for the paper-trading sandbox.

All knobs live here. Defaults are tuned to be HONEST about frictions: a
strategy that only "wins" with slippage = 0 is dead-on-arrival.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


# ----- bar-frequency annualization factors ----------------------------------
BARS_PER_TRADING_DAY = {
    "1d": 1,
    "1h": 7,       # 6.5h regular session, round up
    "30m": 13,
    "15m": 26,
    "5m": 78,
    "1m": 390,
}
TRADING_DAYS_PER_YEAR = 252


def bars_per_year(interval: str) -> int:
    if interval not in BARS_PER_TRADING_DAY:
        raise ValueError(f"unsupported interval {interval}")
    return BARS_PER_TRADING_DAY[interval] * TRADING_DAYS_PER_YEAR


# ----- yfinance max-history per interval ------------------------------------
# These are conservative caps so requests don't silently truncate.
MAX_DAYS_PER_INTERVAL = {
    "1d": 50_000,
    "1h": 720,
    "30m": 58,
    "15m": 58,
    "5m": 58,
    "1m": 7,
}


# ----- config dataclasses ---------------------------------------------------
@dataclass(frozen=True)
class ExecutionConfig:
    """Slippage + commission, applied at fill (i.e. NEXT bar's open)."""
    slippage_bps_per_side: float = 2.0
    market_impact_bps_per_side: float = 1.0
    commission_per_trade: float = 0.0  # $ per side; default $0 (retail)

    @property
    def total_cost_bps_per_side(self) -> float:
        return self.slippage_bps_per_side + self.market_impact_bps_per_side


@dataclass(frozen=True)
class RiskConfig:
    max_weight: float = 1.0       # 100% of equity, no leverage
    daily_loss_stop_pct: float = 0.02  # 2% intraday drawdown -> flat for the day


@dataclass(frozen=True)
class MomentumParams:
    lookback_bars: int = 12       # net-positive over the last N bars
    ema_span: int = 20            # price must be above this EMA


@dataclass(frozen=True)
class MeanRevParams:
    rsi_period: int = 14
    rsi_buy: float = 30.0
    rsi_exit: float = 70.0


@dataclass(frozen=True)
class BreakoutParams:
    high_lookback: int = 20       # break above prior-N-bar high triggers entry
    stop_lookback: int = 10       # exit if close < prior-M-bar low


@dataclass(frozen=True)
class RunConfig:
    ticker: str = "QQQ"
    interval: str = "5m"
    n_windows: int = 2            # brief: at least 2 separate windows
    window_trading_days: int | None = None  # None -> default per interval
    starting_equity: float = 10_000.0
    data_dir: str = "data"
    reports_dir: str = "reports"

    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    momentum: MomentumParams = field(default_factory=MomentumParams)
    meanrev: MeanRevParams = field(default_factory=MeanRevParams)
    breakout: BreakoutParams = field(default_factory=BreakoutParams)

    def default_window_days(self) -> int:
        # Pick window lengths that keep us inside yfinance's interval caps and
        # are long enough to be informative.
        if self.interval == "1d":
            return 252  # ~1 trading year per window
        if self.interval == "1h":
            return 60   # ~3 months
        if self.interval in ("15m", "30m", "5m"):
            return 22   # ~1 month — two non-overlapping fit inside the 60d cap
        if self.interval == "1m":
            return 3    # 1m is capped at 7d, so 2x3d windows
        raise ValueError(self.interval)

    def resolved_window_days(self) -> int:
        return self.window_trading_days or self.default_window_days()
