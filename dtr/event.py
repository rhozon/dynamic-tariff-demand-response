"""Event study, fatigue and timing profiles on household-averaged series.

With household x hour-of-day x year and date x hour-of-day fixed effects and a treatment that
varies only by group and hour, the difference-in-differences coefficients can be estimated from
D_t = mean ToU consumption - mean Std consumption at hour t, regressed on the event indicators and
hour-of-day dummies within each year. The 2012 placebo uses the same design built from the 2013
calendar moved 364 days back. Uncertainty comes from a household bootstrap (resampling households
within each group), which plays the role of clustering by household. r/did.R runs the headline
coefficients on the household panel with fixest; the two must agree.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import panel

ES_TYPES = {("High", 3): "H3", ("High", 6): "H6", ("Low", 3): "L3", ("Low", 6): "L6"}
BEFORE, AFTER = 4, 3


def matrix(df: pd.DataFrame, value: str = "kwh") -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Long panel (hh, tou, hour, value) -> (Y households x hours with NaN, tou flags, hh ids, hours)."""
    hhs = df[["hh", "tou"]].drop_duplicates("hh").sort_values("hh").reset_index(drop=True)
    hours = pd.DatetimeIndex(np.sort(df["hour"].unique()))
    r = pd.Index(hhs["hh"]).get_indexer(df["hh"])
    c = hours.get_indexer(df["hour"])
    Y = np.full((len(hhs), len(hours)), np.nan, dtype=np.float32)
    Y[r, c] = df[value].to_numpy(dtype=np.float32)
    return Y, hhs["tou"].to_numpy(), hhs["hh"].to_numpy(), hours


def standalone_low(ev: pd.DataFrame, gap_hours: int = 12) -> pd.DataFrame:
    hi = ev[ev.tariff == "High"]["start"]
    lo = ev[ev.tariff == "Low"].copy()
    near = lo["start"].apply(lambda s: ((hi - s).abs() <= pd.Timedelta(hours=gap_hours)).any())
    return lo[~near]


def design(hours: pd.DatetimeIndex, tariff: pd.Series, ev: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Treatment columns for hours (aligned with `tariff`, same index as hours).

    kind: 'pooled' (High, Low), 'month' (High x month, Low x month), 'timing' (High by duration
    and start hour), 'es' (event time around 3 h and 6 h High events and standalone Low events),
    'es_q' (the same by quarter).
    """
    t = pd.Series(np.asarray(tariff), index=hours)
    hi, lo = (t == "High").astype(float), (t == "Low").astype(float)
    if kind == "pooled":
        return pd.DataFrame({"High": hi, "Low": lo})
    if kind == "month":
        cols = {}
        for m in range(1, 13):
            mm = (hours.month == m).astype(float)
            cols[f"High_m{m}"], cols[f"Low_m{m}"] = hi * mm, lo * mm
        X = pd.DataFrame(cols, index=hours)
        return X.loc[:, X.sum() > 0]
    if kind == "timing":
        cols = {"Low": lo}
        evh = ev[ev.tariff == "High"]
        lab = pd.Series("", index=hours)
        for e in evh.itertuples():
            dur = {3: "3h", 6: "6h"}.get(int(e.hours), "other")
            when = "17h" if e.start.hour == 17 else "other start"
            span = (hours >= e.start) & (hours < e.start + pd.Timedelta(hours=int(e.hours)))
            lab[span] = f"High {dur}, {when}"
        for k in sorted(set(lab) - {""}):
            cols[k] = (lab == k).astype(float)
        return pd.DataFrame(cols, index=hours)
    if kind in ("es", "es_q"):
        sel = pd.concat([ev[ev.tariff == "High"], standalone_low(ev)])
        sel = sel[[(r.tariff, int(r.hours)) in ES_TYPES for r in sel.itertuples()]]
        rel = panel.relative_hours(pd.Series(hours), sel, before=BEFORE, after=AFTER)
        rel = rel.merge(sel[["start", "tariff", "hours"]].rename(columns={"start": "ev_start"}), on="ev_start")
        key = rel.apply(lambda r: ES_TYPES[(r.tariff, int(r.hours))], axis=1)
        if kind == "es_q":
            key = key + "_Q" + rel["ev_start"].dt.quarter.astype(str)
        rel["key"] = key + "_k" + rel["rel"].astype(str)
        lab = pd.Series("", index=hours)
        lab.loc[pd.DatetimeIndex(rel["hour"])] = rel["key"].to_numpy()
        cols = {k: (lab == k).astype(float) for k in sorted(set(lab) - {""})}
        cols["High_other"] = hi * (lab == "")
        cols["Low_other"] = lo * (lab == "")
        X = pd.DataFrame(cols, index=hours)
        return X.loc[:, X.sum() > 0]
    raise ValueError(kind)


def fe_ols(D: np.ndarray, X: np.ndarray, hod: np.ndarray) -> np.ndarray:
    """OLS of D (n,) or (n, B) on X with hour-of-day dummies; returns coefficients on X."""
    H = np.eye(24)[hod]
    Z = np.hstack([X, H])
    ok = ~np.isnan(D if D.ndim == 1 else D[:, 0])
    beta, *_ = np.linalg.lstsq(Z[ok], D[ok], rcond=None)
    return beta[: X.shape[1]]


def group_diff(Y: np.ndarray, tou: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Mean ToU minus mean Std per hour; w (B, households) bootstrap weights give (hours, B)."""
    M = ~np.isnan(Y)
    Y0 = np.where(M, Y, 0).astype(np.float64)
    if w is None:
        w = np.ones((1, Y.shape[0]))
    out = []
    for g in (1, 0):
        wg = w * (tou == g)
        num, den = wg @ Y0, wg @ M
        out.append(num / np.maximum(den, 1))
    return (out[0] - out[1]).T.squeeze()


def boot_weights(tou: np.ndarray, B: int, seed: int = 14) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = np.zeros((B, len(tou)))
    for g in (0, 1):
        idx = np.flatnonzero(tou == g)
        for b in range(B):
            w[b, idx] = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx))
    return w


def estimate(Y: np.ndarray, tou: np.ndarray, hours: pd.DatetimeIndex, tariff: pd.Series, ev: pd.DataFrame,
             kind: str, w: np.ndarray) -> pd.DataFrame:
    """Point estimates and bootstrap draws for one year (calendar given by tariff/ev)."""
    X = design(hours, tariff, ev, kind)
    hod = hours.hour.to_numpy()
    b0 = fe_ols(group_diff(Y, tou), X.to_numpy(), hod)
    bB = fe_ols(group_diff(Y, tou, w), X.to_numpy(), hod)
    return pd.DataFrame({"term": X.columns, "coef": b0}), pd.DataFrame(bB, index=X.columns)
