"""Household-level response to High prices, for the causal forest (r/grf.R).

For each household and each High hour, consumption minus the household's own mean at that hour of
the day on days without any price event in the same month. Averaged over the High hours of 2013
this is the household's raw response; the same quantity over the 2012 placebo hours removes what a
High hour looks like anyway (season, time of day). The outcome is the 2013 value minus the 2012
value. Std households have the same outcome with no price signal, so the forest compares like with like.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def by_day(Y: np.ndarray, hours: pd.DatetimeIndex) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """households x hours -> households x days x 24 (hours must be whole days, NaN where missing)."""
    days = pd.DatetimeIndex(hours.normalize().unique())
    full = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in range(24)])
    idx = full.get_indexer(hours)
    Z = np.full((Y.shape[0], len(full)), np.nan, dtype=np.float32)
    Z[:, idx] = Y
    return Z.reshape(Y.shape[0], len(days), 24), days


def household_response(Y: np.ndarray, hours: pd.DatetimeIndex, tariff: pd.Series, target: str = "High") -> np.ndarray:
    """Mean over `target` hours of (consumption - own mean at that hour on event-free days of the month)."""
    Z, days = by_day(Y, hours)
    t = pd.Series(np.asarray(tariff), index=hours)
    T = np.full((len(days), 24), "Normal", dtype=object)
    di = days.get_indexer(hours.normalize())
    T[di, hours.hour] = t.to_numpy()
    event_day = (T != "Normal").any(axis=1)
    out = np.zeros(Y.shape[0])
    cnt = np.zeros(Y.shape[0])
    for m in np.unique(days.month):
        md = days.month == m
        ref = np.nanmean(Z[:, md & ~event_day, :], axis=1)          # households x 24
        for d in np.flatnonzero(md):
            hs = np.flatnonzero(T[d] == target)
            if len(hs) == 0:
                continue
            diff = Z[:, d, hs] - ref[:, hs]
            ok = ~np.isnan(diff)
            out += np.where(ok, diff, 0).sum(axis=1)
            cnt += ok.sum(axis=1)
    return out / np.maximum(cnt, 1)


def bills(Y13: np.ndarray, hours13: pd.DatetimeIndex, tariff13: pd.Series, prices: dict, flat: float) -> pd.DataFrame:
    """2013 bill per household (pounds, over the hours observed) on the dynamic and on the flat tariff."""
    p = pd.Series(np.asarray(tariff13), index=hours13).map(prices).to_numpy()
    Y0 = np.nan_to_num(Y13)
    dyn = (Y0 * p).sum(axis=1) / 100
    fl = Y0.sum(axis=1) * flat / 100
    return pd.DataFrame({"bill_dynamic": dyn, "bill_flat": fl, "kwh_2013": Y0.sum(axis=1)})
