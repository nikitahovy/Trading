"""Long/flat strategies.

Each strategy emits a `target_weight` series indexed by bar timestamp. The
weight for bar `t` may only depend on data through bar `t-1`'s close. The
execution layer is responsible for filling that target at bar `t`'s open with
slippage applied — this module knows nothing about fills.

Strategies are intentionally simple. The point of the sandbox is to see what
costs do to even the simplest edges.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import BreakoutParams, MeanRevParams, MomentumParams


# --------------------------------------------------------------------- helpers
def _rsi_wilder(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    # Wilder's smoothing == EWM with alpha = 1/period.
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(50.0)  # before warmup, neutral
    return rsi


def _shifted_signal_to_target(raw_signal_at_t: pd.Series) -> pd.Series:
    """Convert a 'I want to be in position X *after* bar t closes' signal into
    a target-weight series consumed by the execution layer.

    Convention: target_weight.loc[t] is the weight we want IN FORCE during bar
    t — i.e. set by the signal that fired at bar t-1's close. We therefore
    shift the raw signal by one bar. This is the only place the no-lookahead
    rule is enforced; getting it wrong here invalidates everything.
    """
    return raw_signal_at_t.shift(1).fillna(0.0)


# --------------------------------------------------------------- strategies
@dataclass(frozen=True)
class StrategyOutput:
    target_weight: pd.Series
    raw_signal: pd.Series  # for diagnostics / printing first 15 trades


def momentum(bars: pd.DataFrame, p: MomentumParams) -> StrategyOutput:
    """Long if last N bar returns net positive AND price > short EMA. Else flat."""
    close = bars["close"]
    ret = close.pct_change()
    net = ret.rolling(p.lookback_bars).sum()
    ema = close.ewm(span=p.ema_span, adjust=False).mean()
    raw = ((net > 0) & (close > ema)).astype(float)
    return StrategyOutput(target_weight=_shifted_signal_to_target(raw), raw_signal=raw)


def meanrev(bars: pd.DataFrame, p: MeanRevParams) -> StrategyOutput:
    """RSI(period) < buy_threshold => long; > exit_threshold => flat; else hold."""
    rsi = _rsi_wilder(bars["close"], p.rsi_period)
    raw = pd.Series(np.nan, index=bars.index)
    raw[rsi < p.rsi_buy] = 1.0
    raw[rsi > p.rsi_exit] = 0.0
    raw = raw.ffill().fillna(0.0)
    return StrategyOutput(target_weight=_shifted_signal_to_target(raw), raw_signal=raw)


def breakout(bars: pd.DataFrame, p: BreakoutParams) -> StrategyOutput:
    """Long when close breaks above prior M-bar high; flat when close drops below prior N-bar low."""
    close = bars["close"]
    prior_high = bars["high"].rolling(p.high_lookback).max().shift(1)
    prior_low = bars["low"].rolling(p.stop_lookback).min().shift(1)
    raw = pd.Series(np.nan, index=bars.index)
    raw[close > prior_high] = 1.0
    raw[close < prior_low] = 0.0
    raw = raw.ffill().fillna(0.0)
    return StrategyOutput(target_weight=_shifted_signal_to_target(raw), raw_signal=raw)


STRATEGY_REGISTRY = {
    "momentum": ("momentum", momentum),
    "meanrev": ("meanrev", meanrev),
    "breakout": ("breakout", breakout),
}


def run_strategy(name: str, bars: pd.DataFrame, cfg) -> StrategyOutput:
    if name not in STRATEGY_REGISTRY:
        raise ValueError(f"unknown strategy '{name}'; available: {list(STRATEGY_REGISTRY)}")
    _, fn = STRATEGY_REGISTRY[name]
    params = getattr(cfg, name)
    return fn(bars, params)
