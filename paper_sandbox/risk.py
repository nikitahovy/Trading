"""Hard risk controls applied on top of strategy intent.

Currently: per-session loss stop. If intraday equity drawdown from session
start exceeds `daily_loss_stop_pct`, we force the desired weight to 0 for the
rest of the session and never re-enter that day.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from config import RiskConfig


@dataclass
class DailyStopState:
    session: pd.Timestamp | None = None
    session_open_equity: float = 0.0
    tripped: bool = False

    def update_session(self, ts: pd.Timestamp, equity: float) -> None:
        day = ts.normalize()
        if self.session is None or day != self.session:
            self.session = day
            self.session_open_equity = equity
            self.tripped = False

    def check(self, current_equity: float, max_loss_pct: float) -> bool:
        if self.session_open_equity <= 0:
            return False
        dd = (current_equity / self.session_open_equity) - 1.0
        if dd <= -abs(max_loss_pct):
            self.tripped = True
        return self.tripped


def apply_risk_overrides(target_weight: float, state: DailyStopState, risk: RiskConfig) -> float:
    if state.tripped:
        return 0.0
    return max(0.0, min(risk.max_weight, target_weight))
