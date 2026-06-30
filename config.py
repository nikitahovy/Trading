"""Configuration for the HMM regime backtest.

Every knob lives here. Defaults are the "honest" baseline from the brief.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class BacktestConfig:
    # Universe / data
    ticker: str = "QQQ"
    start: str = "2007-01-01"
    end: str | None = None  # None = today

    # Feature windows
    vol_window: int = 20
    mom_window: int = 10

    # HMM
    n_components_list: Tuple[int, ...] = (3, 4)
    cov_type: str = "full"
    hmm_n_iter: int = 200
    hmm_random_state: int = 42
    hmm_n_restarts: int = 3

    # Walk-forward
    warmup_years: int = 3  # Brief: at least 3y of data before first trade

    # Position sizing per regime
    weight_risk_on: float = 1.0
    weight_neutral: float = 0.5
    weight_risk_off: float = 0.0

    # Frictions
    cost_bps: float = 3.0  # per unit of |Δweight|
    cash_yield_annual: float = 0.02

    # Capital
    starting_equity: float = 10_000.0

    # I/O
    data_dir: str = "data"
    reports_dir: str = "reports"
    cache_max_age_days: int = 7
