"""Hourly household panel, with the 2013 price calendar and its two placebo copies.

Every 2013 price event starts on the hour and lasts whole hours, so summing the two half hours
of each hour keeps every price change exactly while halving the panel.

Placebos: each date of July to December 2012 gets the 2013 calendar of the date 364 days later
(same weekday, same week of the year), and each date of January and February 2014 the calendar of
the date 364 days earlier. Before 2013 everyone paid a flat rate, and the dynamic tariff ended on
31 December 2013, so in both windows the "effect" of the calendar should be zero (in 2014, unless
habits outlived the tariff). Most smart meters were installed during the first half of 2012, so
the earlier placebo starts in July 2012.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PLACEBO_SHIFT_DAYS = 364


def hourly_tariff(t: pd.DataFrame) -> pd.DataFrame:
    """Half-hourly calendar -> hourly (an hour takes the price of its first half hour)."""
    t = t.copy()
    t["hour"] = t["ts"].dt.floor("h")
    h = t.groupby("hour", as_index=False)["tariff"].first()
    return h


def with_placebo(h: pd.DataFrame) -> pd.DataFrame:
    """Stack the 2013 calendar with its placebo copies. Columns hour, tariff, period."""
    real = h.assign(period="trial")
    pre = h.assign(hour=h["hour"] - pd.Timedelta(days=PLACEBO_SHIFT_DAYS))
    pre = pre[(pre["hour"] >= "2012-07-01") & (pre["hour"] < "2013-01-01")].assign(period="pre")
    post = h.assign(hour=h["hour"] + pd.Timedelta(days=PLACEBO_SHIFT_DAYS))
    post = post[(post["hour"] >= "2014-01-01") & (post["hour"] < "2014-02-28")].assign(period="post")
    return pd.concat([pre, real, post], ignore_index=True)


def events(h: pd.DataFrame) -> pd.DataFrame:
    """One row per High or Low event: start hour, tariff, duration in hours."""
    h = h.sort_values("hour").reset_index(drop=True)
    new = (h["tariff"] != h["tariff"].shift()) | (h["hour"].diff() != pd.Timedelta(hours=1))
    h["block"] = new.cumsum()
    b = h.groupby("block").agg(tariff=("tariff", "first"), start=("hour", "first"), hours=("hour", "size"))
    return b[b["tariff"] != "Normal"].reset_index(drop=True)


def stratified_sample(pre: pd.DataFrame, n: int, seed: int = 14, strata: int = 10) -> pd.DataFrame:
    """Sample n households from `pre` (hh, pre_mean) keeping the distribution of pre-period means."""
    pre = pre.copy()
    pre["stratum"] = pd.qcut(pre["pre_mean"].rank(method="first"), strata, labels=False)
    rng = np.random.default_rng(seed)
    share = n / len(pre)
    parts = []
    for _, g in pre.groupby("stratum"):
        k = min(len(g), int(round(share * len(g))))
        parts.append(g.iloc[rng.choice(len(g), size=k, replace=False)])
    return pd.concat(parts).drop(columns="stratum")


def relative_hours(hours: pd.Series, ev: pd.DataFrame, before: int = 4, after: int = 4) -> pd.DataFrame:
    """For each hour, the nearest event (of those given) whose window [start-before, end+after) covers it.

    Returns columns hour, ev_start, ev_hours, rel (hours since start; negative before it).
    """
    out = []
    hs = pd.DataFrame({"hour": pd.to_datetime(hours.unique())}).sort_values("hour")
    for e in ev.itertuples():
        lo = e.start - pd.Timedelta(hours=before)
        hi = e.start + pd.Timedelta(hours=int(e.hours) + after)
        w = hs[(hs["hour"] >= lo) & (hs["hour"] < hi)].copy()
        w["ev_start"], w["ev_hours"] = e.start, int(e.hours)
        w["rel"] = ((w["hour"] - e.start) / pd.Timedelta(hours=1)).astype(int)
        out.append(w)
    if not out:
        return pd.DataFrame(columns=["hour", "ev_start", "ev_hours", "rel"])
    r = pd.concat(out)
    r["dist"] = r["rel"].abs()
    return r.sort_values(["hour", "dist"]).drop_duplicates("hour").drop(columns="dist")
