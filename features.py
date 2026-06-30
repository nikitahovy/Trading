"""Feature engineering.

All features computed strictly from past data — rolling windows are causal
(pandas default). Standardization happens in model.py using training-window
statistics only; do NOT z-score here or you'll leak the future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLS = ["log_ret", "vol_20", "mom_10"]


def build_features(prices: pd.DataFrame, vol_window: int = 20, mom_window: int = 10) -> pd.DataFrame:
    px = prices["adj_close"].astype(float)
    log_px = np.log(px)
    log_ret = log_px.diff()
    vol = log_ret.rolling(vol_window).std() * np.sqrt(252.0)
    mom = log_px.diff(mom_window)

    feats = pd.DataFrame(
        {"log_ret": log_ret, "vol_20": vol, "mom_10": mom},
        index=prices.index,
    )
    feats = feats.dropna()
    # Standardize to canonical column order regardless of windows used.
    return feats[FEATURE_COLS] if all(c in feats.columns for c in FEATURE_COLS) else feats
