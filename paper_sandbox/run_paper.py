"""Paper-trading sandbox orchestrator.

This script will NEVER place a real order. Hard rule from the brief:
no broker connection, no API keys for funded accounts, simulation only.

Examples:
    python run_paper.py
    python run_paper.py --interval 5m --strategy momentum
    python run_paper.py --strategy all --interval 15m --refresh
    python run_paper.py --interval 1d --strategy breakout
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from config import ExecutionConfig, RunConfig
from data import load_bars, make_windows
from execution import simulate
from report import (
    format_first_trades,
    format_summary,
    label_dead_on_arrival,
    save_all_plots,
    summarize,
)
from strategies import STRATEGY_REGISTRY, run_strategy

ALL_STRATEGIES = list(STRATEGY_REGISTRY.keys())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Paper-trading sandbox (simulation only)")
    p.add_argument("--ticker", default=None)
    p.add_argument("--interval", default=None, choices=["1d", "1h", "30m", "15m", "5m", "1m"])
    p.add_argument(
        "--strategy",
        default="all",
        help=f"one of {ALL_STRATEGIES} or 'all' (default)",
    )
    p.add_argument("--n-windows", type=int, default=None)
    p.add_argument("--window-days", type=int, default=None)
    p.add_argument("--slippage-bps", type=float, default=None, help="per side, default 2 bps")
    p.add_argument("--impact-bps", type=float, default=None, help="per side, default 1 bp")
    p.add_argument("--commission", type=float, default=None, help="$ per side, default 0")
    p.add_argument("--refresh", action="store_true", help="bypass parquet cache")
    return p.parse_args()


def build_cfg(args: argparse.Namespace) -> RunConfig:
    cfg = RunConfig()
    over: dict = {}
    if args.ticker is not None:
        over["ticker"] = args.ticker
    if args.interval is not None:
        over["interval"] = args.interval
    if args.n_windows is not None:
        over["n_windows"] = args.n_windows
    if args.window_days is not None:
        over["window_trading_days"] = args.window_days

    exec_over: dict = {}
    if args.slippage_bps is not None:
        exec_over["slippage_bps_per_side"] = args.slippage_bps
    if args.impact_bps is not None:
        exec_over["market_impact_bps_per_side"] = args.impact_bps
    if args.commission is not None:
        exec_over["commission_per_trade"] = args.commission
    if exec_over:
        over["execution"] = replace(cfg.execution, **exec_over)

    return replace(cfg, **over) if over else cfg


def resolve_strategies(arg: str) -> list[str]:
    if arg == "all":
        return ALL_STRATEGIES
    if arg in STRATEGY_REGISTRY:
        return [arg]
    raise SystemExit(f"unknown strategy '{arg}'; available: {ALL_STRATEGIES + ['all']}")


def main() -> int:
    args = parse_args()
    cfg = build_cfg(args)
    strategies = resolve_strategies(args.strategy)
    reports_dir = Path(cfg.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    window_days = cfg.resolved_window_days()

    print(
        f"sandbox: ticker={cfg.ticker} interval={cfg.interval} "
        f"strategies={strategies} windows={cfg.n_windows}x{window_days}td "
        f"slip={cfg.execution.slippage_bps_per_side}bps impact={cfg.execution.market_impact_bps_per_side}bps "
        f"commission=${cfg.execution.commission_per_trade}/side"
    )

    windows = make_windows(cfg.interval, cfg.n_windows, window_days)
    print("windows:")
    for i, (s, e) in enumerate(windows, start=1):
        print(f"  W{i}: {s.date()}  -> {e.date()}")

    zero_cost_execution = ExecutionConfig(
        slippage_bps_per_side=0.0,
        market_impact_bps_per_side=0.0,
        commission_per_trade=0.0,
    )

    transcript: list[str] = []

    def emit(s: str) -> None:
        print(s)
        transcript.append(s)

    for w_idx, (start, end) in enumerate(windows, start=1):
        emit("")
        emit("#" * 78)
        emit(f"# Window {w_idx}: {start.date()} -> {end.date()}  ({cfg.interval})")
        emit("#" * 78)
        try:
            bars = load_bars(cfg.ticker, cfg.interval, start, end, cfg.data_dir, refresh=args.refresh)
        except Exception as e:
            emit(f"  !! failed to load bars for W{w_idx}: {e}")
            continue
        emit(f"  loaded {len(bars):,} bars  {bars.index.min()} -> {bars.index.max()}")

        for strat in strategies:
            emit("")
            emit(f"--- {strat} @ {cfg.interval}  W{w_idx} ---")
            sig = run_strategy(strat, bars, cfg)

            # 1) With realistic costs (the headline).
            res = simulate(bars, sig.target_weight, sig.raw_signal, cfg)
            tag_costed = f"{strat}_{cfg.interval}_W{w_idx}_costed"
            save_all_plots(res, cfg.starting_equity, reports_dir, tag_costed,
                            title_prefix=f"{strat} {cfg.interval} W{w_idx} costed")
            s_costed = summarize(res, cfg.starting_equity, cfg.interval, strat, label="costed")
            emit(format_summary(s_costed))
            emit("")
            emit(format_first_trades(res.trades, n=15))

            # 2) Same window, zero slippage / commission — DOA check.
            res0 = simulate(
                bars, sig.target_weight, sig.raw_signal, cfg,
                execution=zero_cost_execution,
            )
            tag_zero = f"{strat}_{cfg.interval}_W{w_idx}_zerocost"
            save_all_plots(res0, cfg.starting_equity, reports_dir, tag_zero,
                            title_prefix=f"{strat} {cfg.interval} W{w_idx} zerocost")
            s_zero = summarize(res0, cfg.starting_equity, cfg.interval, strat, label="zerocost")
            emit("")
            emit("--- same run with slippage=0 & commission=0 ---")
            emit(format_summary(s_zero))
            doa = label_dead_on_arrival(s_costed, s_zero)
            if doa:
                emit(doa)

    summary_path = reports_dir / "summary.txt"
    summary_path.write_text("\n".join(transcript))
    print(f"\nwrote {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
