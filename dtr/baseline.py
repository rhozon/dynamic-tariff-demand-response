"""Counterfactual consumption ("baseline") for the dynamic-tariff households.

Two families:
* market baselines used in demand response settlement: the mean of the same hour over the 10 most
  recent event-free days of the same day type ("10 of 10"), with and without a same-day adjustment
  (scaled by actual/baseline over the three hours that end one hour before the event, capped at +-20%);
* LightGBM trained only on flat-rate (Std) households: the household's own recent history, its 2012
  level, calendar, temperature and, in the full version, the mean consumption of the Std group in the
  same hour.

All are scored out of sample on Normal hours of event-free days in 2013 (Std households held out of
training and every dynamic-tariff household), then used to measure the response in High and Low hours.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ADJ_CAP = 0.2


def prior_mean(Z: np.ndarray, eligible: np.ndarray, k: int, same_type: np.ndarray | None = None) -> np.ndarray:
    """For each day d: mean over the k most recent eligible days before d (households x days x 24)."""
    n_days = Z.shape[1]
    out = np.full(Z.shape, np.nan, dtype=np.float32)
    elig_idx = np.flatnonzero(eligible)
    for d in range(n_days):
        prev = elig_idx[elig_idx < d]
        if same_type is not None:
            prev = prev[same_type[prev] == same_type[d]]
        prev = prev[-k:]
        if len(prev) < max(3, k // 2):
            continue
        with np.errstate(all="ignore"):
            out[:, d, :] = np.nanmean(Z[:, prev, :], axis=1)
    return out


def day_adjusted(Z: np.ndarray, base: np.ndarray, start_hour: np.ndarray) -> np.ndarray:
    """Scale each day's baseline by actual/baseline over hours [start-4, start-1); start_hour per day."""
    out = base.copy()
    for d in range(Z.shape[1]):
        s = int(start_hour[d])
        w = slice(max(0, s - 4), max(1, s - 1))
        with np.errstate(all="ignore"):
            r = np.nansum(Z[:, d, w], axis=1) / np.nansum(base[:, d, w], axis=1)
        r = np.clip(np.nan_to_num(r, nan=1.0, posinf=1.0), 1 - ADJ_CAP, 1 + ADJ_CAP)
        out[:, d, :] = base[:, d, :] * r[:, None]
    return out


def features(Z: np.ndarray, days: pd.DatetimeIndex, event_day: np.ndarray, std_mask: np.ndarray,
             temp: np.ndarray, pre: pd.DataFrame) -> dict[str, np.ndarray]:
    """Feature cubes (households x days x 24) for the gradient boosting baseline."""
    nh, nd, _ = Z.shape
    free = ~event_day
    f = {"lag7": prior_mean(Z, free, 7), "lag28": prior_mean(Z, free, 28)}
    yr = np.full(Z.shape, np.nan, dtype=np.float32)
    yr[:, 364:, :] = Z[:, :-364, :]
    f["year_ago"] = yr
    with np.errstate(all="ignore"):
        std_now = np.nanmean(Z[std_mask], axis=0)                        # days x 24
    f["std_now"] = np.broadcast_to(std_now, Z.shape)
    f["temp"] = np.broadcast_to(temp, Z.shape)
    f["hod"] = np.broadcast_to(np.arange(24, dtype=np.float32), Z.shape)
    f["dow"] = np.broadcast_to(days.dayofweek.to_numpy(dtype=np.float32)[None, :, None], Z.shape)
    f["month"] = np.broadcast_to(days.month.to_numpy(dtype=np.float32)[None, :, None], Z.shape)
    for c in ("pre_daily_kwh", "pre_peak_share"):
        f[c] = np.broadcast_to(pre[c].to_numpy(dtype=np.float32)[:, None, None], Z.shape)
    return f


def to_table(f: dict[str, np.ndarray], Z: np.ndarray, hh_idx: np.ndarray, day_idx: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    cols = {k: v[np.ix_(hh_idx, day_idx)].reshape(-1) for k, v in f.items()}
    return pd.DataFrame(cols), Z[np.ix_(hh_idx, day_idx)].reshape(-1)


def errors(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    ok = ~np.isnan(actual) & ~np.isnan(pred)
    a, p = actual[ok], pred[ok]
    return {"n": int(ok.sum()), "mae": float(np.mean(np.abs(a - p))), "bias": float(np.mean(p - a)),
            "wape": float(np.sum(np.abs(a - p)) / np.sum(a))}
