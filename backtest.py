"""Walk-forward backtest engine.

Two entry points:

  * walk_forward(...)     — honest expanding-window, monthly-refit OOS backtest.
  * full_fit_in_sample(...) — one HMM fit on the entire history (lookahead
    allowed). Used purely as a benchmark to quantify overfitting / leakage; do
    NOT confuse with "live" performance.

Both honor the brief's accounting rules: position is decided from data
strictly before day t, applied to day t's return, and costs are charged on
|Δweight| at the bps rate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from config import BacktestConfig
from model import RegimeModel, label_to_weight


@dataclass
class BacktestResult:
    df: pd.DataFrame  # per-day audit trail
    cost_bps: float
    n_components: int
    mode: str  # "oos" | "is"


def _daily_cash_rate(annual: float) -> float:
    return (1.0 + annual) ** (1.0 / 252.0) - 1.0


def _select_refit_dates(trade_days: pd.DatetimeIndex) -> set[pd.Timestamp]:
    refit: list[pd.Timestamp] = []
    last_period: tuple[int, int] | None = None
    for d in trade_days:
        p = (d.year, d.month)
        if p != last_period:
            refit.append(d)
            last_period = p
    return set(refit)


def _weights_from_labels(
    labels: Iterable[str], cfg: BacktestConfig
) -> np.ndarray:
    return np.array(
        [label_to_weight(l, cfg.weight_risk_on, cfg.weight_neutral, cfg.weight_risk_off) for l in labels],
        dtype=float,
    )


def _assemble(
    trade_days: pd.DatetimeIndex,
    arith_ret: pd.Series,
    weights: np.ndarray,
    labels: np.ndarray,
    cfg: BacktestConfig,
    cost_bps: float,
) -> pd.DataFrame:
    cash_d = _daily_cash_rate(cfg.cash_yield_annual)
    rets = arith_ret.reindex(trade_days).to_numpy(dtype=float)
    prev_w = np.concatenate([[0.0], weights[:-1]])
    cost = (cost_bps / 1e4) * np.abs(weights - prev_w)
    strat_ret = weights * rets + (1.0 - weights) * cash_d - cost

    df = pd.DataFrame(
        {
            "ret": rets,
            "weight": weights,
            "label": labels,
            "cost": cost,
            "strat_ret": strat_ret,
        },
        index=trade_days,
    )
    df.index.name = "date"
    df["equity"] = cfg.starting_equity * (1.0 + df["strat_ret"]).cumprod()
    df["bh_equity"] = cfg.starting_equity * (1.0 + df["ret"]).cumprod()
    return df


def _build_arith_returns(prices: pd.DataFrame, index: pd.DatetimeIndex) -> pd.Series:
    px = prices["adj_close"].astype(float)
    r = px.pct_change()
    return r.reindex(index)


def walk_forward(
    features: pd.DataFrame,
    prices: pd.DataFrame,
    cfg: BacktestConfig,
    n_components: int,
    cost_bps: float | None = None,
) -> BacktestResult:
    """Honest expanding-window, monthly-refit backtest with strict no-lookahead.

    Refits at the first trading day of each month after the warmup. The model
    used to set the weight for day d was fit on features strictly before d.
    """
    cost_bps = cfg.cost_bps if cost_bps is None else cost_bps

    first_feat = features.index[0]
    warmup_end = first_feat + pd.DateOffset(years=cfg.warmup_years)
    trade_days = features.index[features.index >= warmup_end]
    if len(trade_days) == 0:
        raise RuntimeError("warmup consumes all data; not enough history to trade")

    refit_set = _select_refit_dates(trade_days)

    current_model: RegimeModel | None = None
    weights = np.empty(len(trade_days), dtype=float)
    labels = np.empty(len(trade_days), dtype=object)

    for i, d in enumerate(trade_days):
        if d in refit_set or current_model is None:
            train_feats = features.loc[features.index < d]
            # Lookahead guard: not a single training row may be dated >= d.
            assert train_feats.index.max() < d, "lookahead leak in training slice"
            current_model = RegimeModel(
                n_components=n_components,
                cov_type=cfg.cov_type,
                n_iter=cfg.hmm_n_iter,
                random_state=cfg.hmm_random_state,
                n_restarts=cfg.hmm_n_restarts,
            ).fit(train_feats)

        feats_through_yday = features.loc[features.index < d]
        assert feats_through_yday.index.max() < d, "lookahead leak in decision slice"
        label = current_model.predict_last_label(feats_through_yday)
        labels[i] = label
        weights[i] = label_to_weight(
            label, cfg.weight_risk_on, cfg.weight_neutral, cfg.weight_risk_off
        )

    arith_ret = _build_arith_returns(prices, trade_days)
    df = _assemble(trade_days, arith_ret, weights, labels, cfg, cost_bps)
    return BacktestResult(df=df, cost_bps=cost_bps, n_components=n_components, mode="oos")


def full_fit_in_sample(
    features: pd.DataFrame,
    prices: pd.DataFrame,
    cfg: BacktestConfig,
    n_components: int,
    cost_bps: float | None = None,
) -> BacktestResult:
    """Lookahead-permitted benchmark: fit once on the entire feature history.

    Trade window matches walk_forward (after warmup) so the IS/OOS numbers are
    directly comparable. The gap quantifies how much edge comes from cheating.
    """
    cost_bps = cfg.cost_bps if cost_bps is None else cost_bps

    model = RegimeModel(
        n_components=n_components,
        cov_type=cfg.cov_type,
        n_iter=cfg.hmm_n_iter,
        random_state=cfg.hmm_random_state,
        n_restarts=cfg.hmm_n_restarts,
    ).fit(features)
    all_labels = model.predict_labels(features)

    first_feat = features.index[0]
    warmup_end = first_feat + pd.DateOffset(years=cfg.warmup_years)
    trade_days = features.index[features.index >= warmup_end]

    # Same convention as OOS: weight for day d derived from data through d-1.
    # The label series is indexed by feature date; shift by one trade day so
    # decision at close of t-1 sets weight on t.
    shifted = all_labels.shift(1).reindex(trade_days)
    if shifted.isna().any():
        # Backfill the very first day to its same-day label as a degenerate
        # case; this can only happen if warmup_end is the first feature row.
        shifted = shifted.fillna(method="bfill")
    labels = shifted.to_numpy()
    weights = _weights_from_labels(labels, cfg)

    arith_ret = _build_arith_returns(prices, trade_days)
    df = _assemble(trade_days, arith_ret, weights, labels, cfg, cost_bps)
    return BacktestResult(df=df, cost_bps=cost_bps, n_components=n_components, mode="is")
