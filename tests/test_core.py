import json
import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from dtr import baseline, event, hetero, panel, policy, quality

DATA = Path(__file__).parent / "data" / "readings.csv"
RES = Path(__file__).resolve().parents[1] / "results"


@pytest.fixture()
def con():
    c = duckdb.connect()
    c.execute(f"""CREATE TABLE raw AS SELECT hh, grp, CAST(ts AS TIMESTAMP) AS ts, CAST(kwh AS DOUBLE) AS kwh
                  FROM read_csv('{DATA.as_posix()}', header = true, all_varchar = true)""")
    return c


def test_quality_flags_each_planted_problem(con):
    quality.flagged(con, "raw")
    r = quality.rule_counts(con).set_index("rule")["rows"]
    assert r["readings"] == 4 * 2 * 14 * 48 + 1
    assert r["f_duplicate"] == 1 and r["f_missing"] == 1 and r["f_negative"] == 1 and r["f_extreme"] == 1
    assert r["f_zero_day"] == 48 and r["f_off_grid"] == 0
    quality.clean(con)
    n = con.execute("SELECT count(*) FROM clean").fetchone()[0]
    assert n == r["readings"] - 1 - 1 - 1 - 1 - 48


def test_coverage_and_eligibility(con):
    quality.flagged(con, "raw"); quality.clean(con)
    periods = {"a": ("2012-03-05", "2012-03-19"), "b": ("2013-03-04", "2013-03-18")}
    cov = quality.coverage(con, periods)
    assert cov[(cov.hh == "H1") & (cov.period == "a")].coverage.iloc[0] == pytest.approx(1.0)
    assert cov[(cov.hh == "H4") & (cov.period == "b")].coverage.iloc[0] == pytest.approx(13 / 14)
    el = quality.eligible(cov, periods=("a", "b"), threshold=0.95)
    assert set(el.hh) == {"H1", "H2", "H3"}


def test_calendar_placebo_keeps_weekday_and_events():
    hh = pd.date_range("2013-01-01", "2013-12-31 23:00", freq="h")
    t = pd.DataFrame({"hour": hh, "tariff": "Normal"})
    t.loc[(t.hour >= "2013-07-10 17:00") & (t.hour < "2013-07-10 20:00"), "tariff"] = "High"
    t.loc[(t.hour >= "2013-07-10 14:00") & (t.hour < "2013-07-10 17:00"), "tariff"] = "Low"
    cal = panel.with_placebo(t)
    pre = cal[(cal.period == "pre") & (cal.tariff == "High")]
    assert len(pre) == 3 and (pre.hour.dt.dayofweek == pd.Timestamp("2013-07-10").dayofweek).all()
    assert pre.hour.min() == pd.Timestamp("2012-07-11 17:00")
    assert cal.groupby("hour").size().max() == 1
    ev = panel.events(t)
    assert ev[["tariff", "hours"]].values.tolist() == [["Low", 3], ["High", 3]]
    half = pd.DataFrame({"ts": pd.date_range("2013-01-01", periods=4, freq="30min"), "tariff": ["Low", "Low", "High", "High"]})
    assert panel.hourly_tariff(half).tariff.tolist() == ["Low", "High"]


def test_stratified_sample_keeps_distribution():
    rng = np.random.default_rng(1)
    pre = pd.DataFrame({"hh": range(1000), "pre_mean": rng.lognormal(2, 0.5, 1000)})
    s = panel.stratified_sample(pre, 200)
    assert len(s) == 200 and s.hh.is_unique
    assert abs(np.median(s.pre_mean) / np.median(pre.pre_mean) - 1) < 0.1


def synthetic_panel(effect=-0.3, seed=0):
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2013-01-01", periods=24 * 60, freq="h")
    tar = pd.Series("Normal", index=hours)
    for d in range(2, 60, 5):
        s = hours[0] + pd.Timedelta(days=d, hours=17)
        tar[(hours >= s) & (hours < s + pd.Timedelta(hours=3))] = "High"
    n = 120
    tou = np.r_[np.ones(n // 2), np.zeros(n // 2)].astype(int)
    common = 0.5 + 0.3 * np.sin(np.arange(len(hours)) * 2 * np.pi / 24) + rng.normal(0, 0.05, len(hours))
    Y = (common + rng.normal(0, 0.1, (n, len(hours)))).astype(np.float32)
    Y[tou == 1] += 0.1
    Y[np.ix_(tou == 1, (tar == "High").to_numpy())] += effect
    return Y, tou, hours, tar


def test_difference_series_recovers_planted_effect_and_placebo_zero():
    Y, tou, hours, tar = synthetic_panel()
    ev = panel.events(pd.DataFrame({"hour": hours, "tariff": tar.values}))
    w = event.boot_weights(tou, 50)
    pt, bb = event.estimate(Y, tou, hours, tar, ev, "pooled", w)
    hi = pt.set_index("term").loc["High", "coef"]
    assert hi == pytest.approx(-0.3, abs=0.02)
    Y0, *_ = synthetic_panel(effect=0.0, seed=1)
    pt0, bb0 = event.estimate(Y0, tou, hours, tar, ev, "pooled", w)
    lo, up = np.percentile(bb0.loc["High"], [2.5, 97.5])
    assert lo < 0 < up
    pe, _ = event.estimate(Y, tou, hours, tar, ev, "es", w)
    k = pe.set_index("term")["coef"]
    assert k["H3_k0"] == pytest.approx(-0.3, abs=0.03) and abs(k["H3_k-2"]) < 0.03


def test_household_response_and_bills():
    Y, tou, hours, tar = synthetic_panel()
    r = hetero.household_response(Y, hours, tar)
    assert r[tou == 1].mean() - r[tou == 0].mean() == pytest.approx(-0.3, abs=0.03)
    b = hetero.bills(np.ones((1, 4), np.float32), pd.date_range("2013-01-01", periods=4, freq="h"),
                     pd.Series(["Normal", "High", "Low", "Normal"]), {"High": 60.0, "Normal": 10.0, "Low": 5.0}, 12.0)
    assert b.bill_dynamic.iloc[0] == pytest.approx(0.85) and b.bill_flat.iloc[0] == pytest.approx(0.48)


def test_market_baseline_uses_prior_eligible_days():
    Z = np.arange(10, dtype=np.float32)[None, :, None].repeat(24, axis=2)
    elig = np.ones(10, bool); elig[8] = False
    m = baseline.prior_mean(Z, elig, k=4)
    assert m[0, 9, 0] == pytest.approx(np.mean([4, 5, 6, 7]))
    adj = baseline.day_adjusted(Z * 1.5, m, np.full(10, 17))
    assert adj[0, 9, 0] == pytest.approx(m[0, 9, 0] * 1.2)    # capped at +20%
    e = baseline.errors(np.array([1.0, 2.0, np.nan]), np.array([1.5, 1.5, 3.0]))
    assert e["n"] == 2 and e["mae"] == pytest.approx(0.5) and e["bias"] == pytest.approx(0.0)


def test_optimiser_hits_the_peak_days():
    base = np.full((6, 24), 10.0)
    base[1, 18] = 30.0; base[4, 18] = 25.0
    months = np.array([1, 1, 1, 2, 2, 2])
    kern = {0: -8.0, 1: -8.0, 2: -8.0, 3: 2.0}
    plan = policy.optimise(base, months, kern, np.ones(6), per_month=1)
    assert sorted(d for d, _ in plan) == [1, 4]
    load = policy.apply(base, plan, kern, np.ones(6))
    assert load.max() < 30.0
    s = policy.summarise(base, load, months, plan, kern, 3)
    assert s["events"] == 2 and s["energy_cut_in_high"] == pytest.approx(48.0)


def walk(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from walk(v)
    else:
        yield x


@pytest.mark.skipif(not (RES / "site.json").exists(), reason="no export yet")
def test_site_json_has_no_nan_and_matches_results():
    D = json.loads((RES / "site.json").read_text(encoding="utf-8"))
    assert not any(isinstance(v, float) and (math.isnan(v) or math.isinf(v)) for v in walk(D))
    did = pd.read_csv(RES / "did.csv")
    hi = did[(did.outcome == "kwh") & (did.term == "high_trial")].coef.iloc[0]
    assert D["did"]["kwh"]["high_trial"]["coef"] == pytest.approx(hi, abs=1e-6)
    pol = pd.read_csv(RES / "policy.csv")
    assert len(D["policy"]) == len(pol)
