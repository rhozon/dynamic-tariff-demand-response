"""Price-event calendar for a neighbourhood feeder, chosen by integer programming.

Feeder: the summed hourly load of N flat-rate households from the panel, winter months of 2013.
Response: the event-study kernel (change in kWh per household in each hour from 4 hours before the
High block to 3 hours after it, which already contains any shift before and rebound after), scaled
by the quarter of the year (fatigue or learning) and by how many feeder households are on the
tariff. Only the observed price levels are used: a High block of 3 or 6 hours as in the trial.

Problem: with at most K events a month, pick the days and start hours that minimise the sum over
months of the monthly feeder peak.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pulp

STARTS = (14, 15, 16, 17, 18, 19)


def apply(base: np.ndarray, plan: list[tuple[int, int]], kernel: dict[int, float], scale: np.ndarray) -> np.ndarray:
    """Load after the events. base: days x 24 (kW); plan: (day, start hour); kernel: rel hour -> kW."""
    load = base.copy()
    for d, s in plan:
        for k, v in kernel.items():
            h = s + k
            if 0 <= h < 24:
                load[d, h] += v * scale[d]
    return load


def _var(prob, name: str, cat: str):
    """PuLP 3+ creates variables through the problem; older versions through LpVariable."""
    if hasattr(prob, "add_variable"):
        return prob.add_variable(name, cat=cat)
    return pulp.LpVariable(name, cat=cat)


def optimise(base: np.ndarray, months: np.ndarray, kernel: dict[int, float], scale: np.ndarray, per_month: int,
             starts=STARTS, time_limit: int = 30) -> list[tuple[int, int]]:
    nd = base.shape[0]
    prob = pulp.LpProblem("feeder_peak", pulp.LpMinimize)
    x = {(d, s): _var(prob, f"x_{d}_{s}", "Binary") for d in range(nd) for s in starts}
    peak = {m: _var(prob, f"peak_{m}", "Continuous") for m in np.unique(months)}
    prob += pulp.lpSum(peak.values())
    for d in range(nd):
        prob += pulp.lpSum(x[d, s] for s in starts) <= 1
        for h in range(24):
            terms = [kernel[h - s] * scale[d] * x[d, s] for s in starts if (h - s) in kernel]
            prob += peak[months[d]] >= base[d, h] + pulp.lpSum(terms)
    for m in peak:
        prob += pulp.lpSum(x[d, s] for d in np.flatnonzero(months == m) for s in starts) <= per_month
    prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit))
    return [(d, s) for (d, s), v in x.items() if v.value() and v.value() > 0.5]


def summarise(base: np.ndarray, load: np.ndarray, months: np.ndarray, plan: list[tuple[int, int]], kernel: dict[int, float],
              hours_high: int) -> dict:
    mp0 = pd.Series(base.max(axis=1)).groupby(months).max()
    mp1 = pd.Series(load.max(axis=1)).groupby(months).max()
    diff = load - base
    in_ev = np.zeros_like(base, dtype=bool)
    for d, s in plan:
        in_ev[d, s:min(24, s + hours_high)] = True
    return {"events": len(plan),
            "season_peak_before": float(base.max()), "season_peak_after": float(load.max()),
            "monthly_peak_cut_mean": float((mp0 - mp1).mean()),
            "energy_cut_in_high": float(-diff[in_ev].sum()),
            "energy_added_outside": float(diff[~in_ev & (diff > 0)].sum()),
            "energy_cut_outside": float(-diff[~in_ev & (diff < 0)].sum())}
