"""Gaussian HMM regime model with training-only scaling and state labeling.

Critical: every quantity that influences the regime label for a given day must
be derived from training data only — scaler, HMM parameters, and the
state->label permutation. State labels are arbitrary across HMM fits, so we
re-derive the mapping from the in-sample mean log-return at every refit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

RISK_ON = "RISK_ON"
NEUTRAL = "NEUTRAL"
RISK_OFF = "RISK_OFF"
LABELS = (RISK_ON, NEUTRAL, RISK_OFF)


@dataclass
class _Scaler:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std


class RegimeModel:
    def __init__(
        self,
        n_components: int,
        cov_type: str = "full",
        n_iter: int = 200,
        random_state: int = 42,
        n_restarts: int = 5,
    ):
        if n_components < 2:
            raise ValueError("n_components must be >= 2")
        self.n_components = n_components
        self.cov_type = cov_type
        self.n_iter = n_iter
        self.random_state = random_state
        self.n_restarts = n_restarts

        self.scaler_: _Scaler | None = None
        self.hmm_: GaussianHMM | None = None
        self.state_to_label_: dict[int, str] | None = None
        self.train_index_: pd.DatetimeIndex | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, features_train: pd.DataFrame) -> "RegimeModel":
        if features_train.empty:
            raise ValueError("empty training features")
        X_raw = features_train.to_numpy(dtype=float)
        mean = X_raw.mean(axis=0)
        std = X_raw.std(axis=0, ddof=0)
        std = np.where(std < 1e-12, 1.0, std)
        self.scaler_ = _Scaler(mean=mean, std=std)
        X = self.scaler_.transform(X_raw)

        best_model: GaussianHMM | None = None
        best_score = -np.inf
        last_err: Exception | None = None
        for k in range(self.n_restarts):
            seed = self.random_state + k
            model = GaussianHMM(
                n_components=self.n_components,
                covariance_type=self.cov_type,
                n_iter=self.n_iter,
                random_state=seed,
                tol=1e-4,
            )
            try:
                model.fit(X)
                s = model.score(X)
            except Exception as e:  # noqa: BLE001
                last_err = e
                continue
            if np.isfinite(s) and s > best_score:
                best_score = s
                best_model = model
        if best_model is None:
            raise RuntimeError(f"HMM failed to fit after {self.n_restarts} restarts: {last_err}")
        self.hmm_ = best_model

        states = best_model.predict(X)
        # Use the raw (unscaled) log-return — column index 0 by convention in features.py.
        ret_col = features_train.columns.get_loc("log_ret")
        per_state_mean = []
        for s in range(self.n_components):
            mask = states == s
            if mask.sum() == 0:
                per_state_mean.append(-np.inf)  # degenerate: park at the bottom
            else:
                per_state_mean.append(float(X_raw[mask, ret_col].mean()))
        order = np.argsort(per_state_mean)  # ascending: worst -> best
        self.state_to_label_ = _assign_labels(order, self.n_components)
        self.train_index_ = features_train.index
        return self

    # -------------------------------------------------------------- predict
    def predict_labels(self, features: pd.DataFrame) -> pd.Series:
        if self.hmm_ is None or self.scaler_ is None or self.state_to_label_ is None:
            raise RuntimeError("model not fit")
        X = self.scaler_.transform(features.to_numpy(dtype=float))
        states = self.hmm_.predict(X)
        labels = np.array([self.state_to_label_[int(s)] for s in states])
        return pd.Series(labels, index=features.index, name="label")

    def predict_last_label(self, features: pd.DataFrame) -> str:
        return str(self.predict_labels(features).iloc[-1])


def _assign_labels(order_ascending: Sequence[int], n: int) -> dict[int, str]:
    """Map HMM state index -> regime label.

    `order_ascending[0]` is the worst-mean state, `order_ascending[-1]` the best.
    For n=3: bottom=RISK_OFF, middle=NEUTRAL, top=RISK_ON.
    For n>=4: bottom=RISK_OFF, top=RISK_ON, all middle states=NEUTRAL.
    """
    mapping: dict[int, str] = {}
    mapping[int(order_ascending[0])] = RISK_OFF
    mapping[int(order_ascending[-1])] = RISK_ON
    for s in order_ascending[1:-1]:
        mapping[int(s)] = NEUTRAL
    if len(mapping) != n:
        raise RuntimeError("label assignment did not cover all states")
    return mapping


def label_to_weight(label: str, weight_risk_on: float, weight_neutral: float, weight_risk_off: float) -> float:
    if label == RISK_ON:
        return weight_risk_on
    if label == NEUTRAL:
        return weight_neutral
    if label == RISK_OFF:
        return weight_risk_off
    raise ValueError(f"unknown label: {label}")
