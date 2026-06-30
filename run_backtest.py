"""HMM regime-detection backtest orchestrator.

Run:
    python run_backtest.py
    python run_backtest.py --ticker SPY --refresh
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from backtest import BacktestResult, full_fit_in_sample, walk_forward
from config import BacktestConfig
from data import load_prices
from features import build_features
from model import RISK_OFF
from report import (
    format_first_changes,
    format_summary,
    regime_pct_in_year,
    save_all_plots,
    summarize_result,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HMM regime backtest")
    p.add_argument("--ticker", default=None)
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--refresh", action="store_true", help="bypass parquet cache")
    p.add_argument("--cost-bps", type=float, default=None)
    p.add_argument(
        "--n-components",
        type=int,
        nargs="+",
        default=None,
        help="override the n_components sweep, e.g. --n-components 3 4",
    )
    return p.parse_args()


def build_config(args: argparse.Namespace) -> BacktestConfig:
    cfg = BacktestConfig()
    over: dict = {}
    if args.ticker is not None:
        over["ticker"] = args.ticker
    if args.start is not None:
        over["start"] = args.start
    if args.end is not None:
        over["end"] = args.end
    if args.cost_bps is not None:
        over["cost_bps"] = args.cost_bps
    if args.n_components is not None:
        over["n_components_list"] = tuple(args.n_components)
    return replace(cfg, **over) if over else cfg


def main() -> int:
    args = parse_args()
    cfg = build_config(args)

    print(f"loading prices for {cfg.ticker} from {cfg.start} ...")
    prices = load_prices(
        ticker=cfg.ticker,
        start=cfg.start,
        end=cfg.end,
        cache_dir=cfg.data_dir,
        cache_max_age_days=cfg.cache_max_age_days,
        refresh=args.refresh,
    )
    print(f"  {len(prices):,} rows  {prices.index.min().date()} -> {prices.index.max().date()}")

    features = build_features(prices, vol_window=cfg.vol_window, mom_window=cfg.mom_window)
    print(f"  {len(features):,} feature rows after warmup of rolling windows")

    reports_dir = Path(cfg.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    output_chunks: list[str] = []

    def emit(s: str) -> None:
        print(s)
        output_chunks.append(s)

    for k in cfg.n_components_list:
        emit("")
        emit(f"### n_components = {k} ###")

        # OOS with costs (the headline result).
        emit(f"running walk-forward OOS n={k} cost={cfg.cost_bps}bps ...")
        oos = walk_forward(features, prices, cfg, n_components=k)
        oos_no_cost = walk_forward(features, prices, cfg, n_components=k, cost_bps=0.0)
        emit(f"running full-fit IS n={k} cost={cfg.cost_bps}bps ...")
        is_res = full_fit_in_sample(features, prices, cfg, n_components=k)

        save_all_plots(oos, prices, reports_dir, tag=f"n{k}_oos")
        save_all_plots(is_res, prices, reports_dir, tag=f"n{k}_is")

        s_oos = summarize_result(oos, cfg.starting_equity)
        s_oos0 = summarize_result(oos_no_cost, cfg.starting_equity)
        s_is = summarize_result(is_res, cfg.starting_equity)

        emit(format_summary(s_oos))
        emit("")
        emit("--- same OOS run with costs = 0 (cost drag check) ---")
        emit(format_summary(s_oos0))
        emit("")
        emit("--- in-sample (single fit, lookahead allowed) ---")
        emit(format_summary(s_is))

        emit("")
        emit(format_first_changes(oos.df, n=15))

        # Crash sanity check.
        for yr in (2008, 2020, 2022):
            pct = regime_pct_in_year(oos.df, yr)
            in_window = (oos.df.index.year == yr).any()
            if not in_window:
                emit(f"  {yr} regime time: (in warmup, not traded)")
                continue
            emit(
                f"  {yr} regime time:  RISK_ON {pct['RISK_ON']*100:5.1f}%   "
                f"NEUTRAL {pct['NEUTRAL']*100:5.1f}%   RISK_OFF {pct['RISK_OFF']*100:5.1f}%"
            )
            if yr in (2008, 2022) and pct["RISK_OFF"] == 0.0:
                emit(
                    f"  *** WARNING *** strategy never went to cash during {yr}; "
                    "regime detector may not be doing its job."
                )

        # Overfitting check.
        sr_is = s_is["strategy"]["sharpe"]
        sr_oos = s_oos["strategy"]["sharpe"]
        if pd.notna(sr_is) and pd.notna(sr_oos) and sr_is > 0 and sr_oos < 0.5 * sr_is:
            emit(
                f"  *** WARNING *** OOS Sharpe ({sr_oos:.2f}) is < 50% of IS Sharpe "
                f"({sr_is:.2f}); strong overfitting / leakage signal."
            )

        # Cost drag.
        drag = s_oos0["strategy"]["final_equity"] - s_oos["strategy"]["final_equity"]
        emit(
            f"  cost drag (no-cost − cost): ${drag:,.2f}  "
            f"({drag / s_oos0['strategy']['final_equity'] * 100:.2f}% of zero-cost final)"
        )

    # Persist the printed transcript so it's reviewable later.
    summary_path = reports_dir / "summary.txt"
    summary_path.write_text("\n".join(output_chunks))
    print(f"\nwrote {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
