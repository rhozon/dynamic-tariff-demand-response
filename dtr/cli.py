"""Command line: python -m dtr.cli {download,build,did,series,hetero,baseline,policy,export,all}

Raw data in DTR_DATA (default ~/data/lcl), intermediate files in DTR_DATA/work,
tables in results/.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, event, panel

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RAW = data.RAW
WORK = RAW / "work"
B = int(os.environ.get("DTR_BOOT", "300"))


def rscript(script: str, *args: str) -> None:
    subprocess.run(["Rscript", str(ROOT / "r" / script), *map(str, args)], check=True)


def load_period(period: str, value: str = "kwh"):
    df = pd.read_parquet(WORK / "panel.parquet", filters=[("period", "==", period)], columns=["hh", "tou", "hour", "kwh", "tariff", "temp"])
    if value == "lkwh":
        df["lkwh"] = np.log(df["kwh"] + 0.01)
    Y, tou, hh, hours = event.matrix(df, value)
    cal = df.drop_duplicates("hour").set_index("hour").reindex(hours)
    return Y, tou, hh, hours, cal["tariff"].fillna("Normal"), cal["temp"]


def calendars():
    h = panel.hourly_tariff(data.tariffs(RAW))
    ev = panel.events(h)
    pre = ev.assign(start=ev["start"] - pd.Timedelta(days=panel.PLACEBO_SHIFT_DAYS))
    post = ev.assign(start=ev["start"] + pd.Timedelta(days=panel.PLACEBO_SHIFT_DAYS))
    return {"trial": ev, "pre": pre[pre["start"] >= "2012-07-02"], "post": post[(post["start"] >= "2014-01-01") & (post["start"] < "2014-02-28")]}


def series() -> None:
    evs = calendars()
    out = []
    for value in ("kwh", "lkwh"):
        mats = {p: load_period(p, value) for p in ("trial", "pre", "post")}
        hh0 = mats["trial"][2]
        assert all((m[2] == hh0).all() for m in mats.values())
        w = event.boot_weights(mats["trial"][1], B)
        for kind in ("pooled", "month", "timing", "es", "es_q"):
            for p, (Y, tou, _, hrs, tar, _) in mats.items():
                pt, bb = event.estimate(Y, tou, hrs, tar, evs[p], kind, w)
                bb = bb.to_numpy()
                out.append(pd.DataFrame({"outcome": value, "kind": kind, "estimate": p, "term": pt["term"],
                                         "coef": pt["coef"], "se": np.std(bb, axis=1, ddof=1),
                                         "lo": np.percentile(bb, 2.5, axis=1), "hi": np.percentile(bb, 97.5, axis=1)}))
        print(value, "done", flush=True)
    pd.concat(out).to_csv(RES / "series.csv", index=False)


def profiles() -> None:
    """Mean ToU and Std consumption by hour on days of each event pattern, 2013 (for the app)."""
    df = pd.read_parquet(WORK / "panel.parquet", filters=[("period", "==", "trial")], columns=["hh", "tou", "hour", "kwh", "tariff"])
    hh = pd.read_parquet(WORK / "households.parquet")[["hh", "pre_daily_kwh"]]
    hh["band"] = pd.qcut(hh["pre_daily_kwh"], 3, labels=["low", "mid", "high"]).astype(str)
    df = df.merge(hh[["hh", "band"]], on="hh")
    df["day"], df["hod"] = df["hour"].dt.normalize(), df["hour"].dt.hour
    cal = df.drop_duplicates("hour")[["hour", "day", "hod", "tariff"]].sort_values("hour")
    code = cal["tariff"].map({"High": "H", "Low": "L", "Normal": "N"})
    daystr = code.groupby(cal["day"]).apply(lambda s_: "".join(s_))

    def key(p_):                       # main price block of the day: first High block, else first Low block
        for ch in ("H", "L"):
            i = p_.find(ch)
            if i >= 0:
                j = i
                while j < 24 and p_[j] == ch:
                    j += 1
                return f"{ch}{i:02d}-{j - i}"
        return "none"
    dkey = daystr.map(key)
    modal = {}
    for k, g in daystr.groupby(dkey):  # modal price of each hour across the days of a group
        modal[k] = "".join(pd.Series([x[h] for x in g]).mode().iloc[0] for h in range(24))
    cnt = dkey.value_counts()
    keep = set(cnt[cnt >= 3].index)
    df["season"] = np.where(df["hour"].dt.quarter.isin([1, 4]), "winter", "summer")
    df["pattern"] = df["day"].map(dkey).map(lambda k: modal[k] if k in keep else None)
    ok = df[df["pattern"].notna()]
    rows = []
    for band in ("all", "low", "mid", "high"):
        s = ok if band == "all" else ok[ok["band"] == band]
        g = s.groupby(["pattern", "season", "tou", "hod"]).agg(kwh=("kwh", "mean")).reset_index()
        nd = s.groupby(["pattern", "season"])["day"].nunique().rename("days").reset_index()
        g = g.merge(nd, on=["pattern", "season"]).assign(band=band)
        rows.append(g)
    pd.concat(rows).to_csv(RES / "profiles.csv", index=False)


def hetero() -> None:
    from . import hetero as H
    Y13, tou, hh, hrs13, t13, _ = load_period("trial")
    Y12, _, _, hrs12, t12, _ = load_period("pre")
    feats = pd.read_parquet(WORK / "households.parquet").set_index("hh").loc[hh].reset_index()
    feats["y"] = H.household_response(Y13, hrs13, t13) - H.household_response(Y12, hrs12, t12)
    feats["y_low"] = H.household_response(Y13, hrs13, t13, "Low") - H.household_response(Y12, hrs12, t12, "Low")
    feats = pd.concat([feats, H.bills(Y13, hrs13, t13, data.PRICES, data.FLAT)], axis=1)
    feats["tou"] = tou
    feats.to_csv(WORK / "hetero.csv", index=False)
    rscript("grf.R", WORK / "hetero.csv", RES)
    f = pd.read_csv(RES / "forest_households.csv")[["hh", "tau_hat", "dr"]]
    feats = feats.merge(f, on="hh")
    t = feats[feats.tou == 1].copy()
    t["saving"] = t["bill_flat"] - t["bill_dynamic"]
    t["use_q"] = pd.qcut(t["pre_daily_kwh"], 5, labels=False) + 1
    t["peak_q"] = pd.qcut(t["pre_peak_share"], 5, labels=False) + 1
    rows = []
    for col in ("use_q", "peak_q"):
        for q, g in t.groupby(col):
            rows.append({"by": col, "quintile": int(q), "households": len(g), "pre_daily_kwh": g.pre_daily_kwh.mean(),
                         "pre_peak_share": g.pre_peak_share.mean(), "response_dr": g.dr.mean(),
                         "response_dr_se": g.dr.std() / np.sqrt(len(g)), "tau_hat": g.tau_hat.mean(),
                         "saving_mean": g.saving.mean(), "saving_median": g.saving.median(),
                         "share_saving": (g.saving > 0).mean(), "bill_flat_mean": g.bill_flat.mean()})
    pd.DataFrame(rows).to_csv(RES / "who_responds.csv", index=False)
    hist = np.histogram(t["tau_hat"], bins=30)
    pd.DataFrame({"lo": hist[1][:-1], "hi": hist[1][1:], "n": hist[0]}).to_csv(RES / "tau_hist.csv", index=False)
    pd.Series({"tou_households": len(t), "share_saving": (t.saving > 0).mean(), "saving_mean": t.saving.mean(),
               "saving_median": t.saving.median(), "saving_p10": t.saving.quantile(.1), "saving_p90": t.saving.quantile(.9),
               "bill_flat_mean": t.bill_flat.mean(), "y_mean_tou": t.y.mean(), "y_mean_std": feats[feats.tou == 0].y.mean(),
               "y_low_mean_tou": t.y_low.mean(), "y_low_mean_std": feats[feats.tou == 0].y_low.mean()}
              ).to_csv(RES / "bills_summary.csv", header=["value"])


def baseline() -> None:
    import lightgbm as lgb
    from . import baseline as BL
    from . import hetero as H
    ev13 = calendars()["trial"]
    Y13, tou, hh, hrs13, t13, temp13 = load_period("trial")
    Y12, _, _, hrs12, t12, temp12 = load_period("pre")
    Z12, d12 = H.by_day(Y12, hrs12)
    Z13, d13 = H.by_day(Y13, hrs13)
    gap = pd.date_range(d12[-1] + pd.Timedelta(days=1), d13[0] - pd.Timedelta(days=1))
    Z = np.concatenate([Z12, np.full((Z12.shape[0], len(gap), 24), np.nan, np.float32), Z13], axis=1)
    days = d12.append(d13) if len(gap) == 0 else d12.append(gap).append(d13)
    tz = pd.concat([temp12, temp13])
    T = np.full((len(days), 24), np.nan, np.float32)
    di = days.get_indexer(tz.index.normalize())
    T[di, tz.index.hour] = tz.to_numpy()
    tar = pd.concat([pd.Series("Normal", index=hrs12), t13])
    TT = np.full((len(days), 24), "Normal", dtype=object)
    TT[days.get_indexer(tar.index.normalize()), tar.index.hour] = tar.to_numpy()
    event_day = (TT != "Normal").any(axis=1)
    pre = pd.read_parquet(WORK / "households.parquet").set_index("hh").loc[hh]
    rng = np.random.default_rng(14)
    std_idx = np.flatnonzero(tou == 0)
    hold = rng.choice(std_idx, size=len(std_idx) // 5, replace=False)
    train_hh = np.setdiff1d(std_idx, hold)
    std_mask = np.zeros(len(tou), bool); std_mask[train_hh] = True
    F = BL.features(Z, days, event_day, std_mask, T, pre)
    y13 = np.flatnonzero(days.year == 2013)
    Xtr, ytr = BL.to_table(F, Z, train_hh, y13)
    ok = ~np.isnan(ytr)
    sub = rng.choice(np.flatnonzero(ok), size=min(3_000_000, ok.sum()), replace=False)
    models = {}
    for name, drop in (("lightgbm", []), ("lightgbm_own_history", ["std_now"])):
        cols = [c for c in Xtr.columns if c not in drop]
        m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=127, min_child_samples=200,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.9, verbose=-1, random_state=14)
        m.fit(Xtr.iloc[sub][cols], ytr[sub])
        models[name] = (m, cols)
    # Predictions for every household in 2013
    preds = {}
    for name, (m, cols) in models.items():
        P = np.full((len(tou), len(y13), 24), np.nan, np.float32)
        for i in range(0, len(tou), 200):
            idx = np.arange(i, min(i + 200, len(tou)))
            X, _ = BL.to_table(F, Z, idx, y13)
            P[idx] = m.predict(X[cols]).reshape(len(idx), len(y13), 24)
        preds[name] = P
    S = (days.dayofweek >= 5).astype(int)          # day type: weekday or weekend
    avg10 = BL.prior_mean(Z, ~event_day, 10, S)[:, y13, :]
    first_high = np.array([np.flatnonzero(TT[d] == "High")[0] if (TT[d] == "High").any() else 17 for d in y13])
    adj = BL.day_adjusted(Z[:, y13, :], avg10, first_high)
    preds["10 of 10"], preds["10 of 10, same-day adjusted"] = avg10, adj
    A = Z[:, y13, :]
    TT13 = TT[y13]
    free = ~event_day[y13]
    rows, resp = [], []
    for name, P in preds.items():
        for grp, mask in (("Std held out", np.isin(np.arange(len(tou)), hold)), ("ToU", tou == 1)):
            a = A[mask][:, free, :].reshape(-1); p = P[mask][:, free, :].reshape(-1)
            rows.append({"baseline": name, "households": grp, **BL.errors(a, p)})
        for tar_ in ("High", "Low"):
            sel = np.broadcast_to(TT13 == tar_, A.shape[1:])
            d_t = (A[tou == 1] - P[tou == 1])[:, sel]
            d_s = (A[hold] - P[hold])[:, sel]
            resp.append({"baseline": name, "tariff": tar_, "tou_actual_minus_baseline": float(np.nanmean(d_t)),
                         "std_actual_minus_baseline": float(np.nanmean(d_s))})
    pd.DataFrame(rows).to_csv(RES / "baseline_errors.csv", index=False)
    pd.DataFrame(resp).to_csv(RES / "baseline_response.csv", index=False)
    imp = models["lightgbm"][0]
    pd.DataFrame({"feature": models["lightgbm"][1], "gain": imp.booster_.feature_importance("gain")}).sort_values(
        "gain", ascending=False).to_csv(RES / "baseline_importance.csv", index=False)


def policy() -> None:
    from . import policy as PO
    from . import hetero as H
    s = pd.read_csv(RES / "series.csv")
    es = s[(s.outcome == "kwh") & (s.kind == "es") & (s.estimate == "trial")]
    esq = s[(s.outcome == "kwh") & (s.kind == "es_q") & (s.estimate == "trial")]
    # Target: the fifth of households with the highest consumption before the trial. The causal
    # forest did not rank households better than this simple rule (see targeting.csv).
    who = pd.read_csv(RES / "who_responds.csv")
    top_use = who[(who.by == "use_q") & (who.quintile == 5)].response_dr.iloc[0]
    all_mean = pd.read_csv(RES / "targeting.csv").set_index("group").loc["all", "mean"]
    Y13, tou, hh, hrs13, t13, _ = load_period("trial")
    Z13, d13 = H.by_day(Y13, hrs13)
    winter = np.flatnonzero(d13.month.isin([1, 2, 11, 12]))
    rng = np.random.default_rng(14)
    N = 200
    pick = rng.choice(np.flatnonzero(tou == 0), size=N, replace=False)
    Zw = Z13[pick][:, winter, :]
    with np.errstate(all="ignore"):
        base = np.nanmean(Zw, axis=0) * N                                  # kW for N households
    months = d13.month.to_numpy()[winter]
    q = d13.quarter.to_numpy()[winter]
    ev13 = calendars()["trial"]
    rows, plans = [], []
    for L in (3, 6):
        ker = {int(t.split("_k")[1]): c for t, c in zip(es.term, es.coef) if t.startswith(f"H{L}_k")}
        inside = [k for k in ker if 0 <= k < L]
        pooled_in = np.mean([ker[k] for k in inside])
        qscale = {}
        for qq in (1, 4):
            kq = esq[esq.term.str.startswith(f"H{L}_Q{qq}_k")]
            vals = [c for t, c in zip(kq.term, kq.coef) if 0 <= int(t.split("_k")[1]) < L]
            qscale[qq] = float(np.clip(np.mean(vals) / pooled_in, 0.25, 2.0)) if len(vals) else 1.0
        scale_q = np.array([qscale[x] for x in q])
        for target in ("all", "top20"):
            mult = 1.0 if target == "all" else 0.2 * top_use / all_mean
            for uptake in (0.25, 0.5, 1.0):
                kern = {k: v * N * uptake * mult for k, v in ker.items()}
                for K in range(0, 9):
                    plan = [] if K == 0 else PO.optimise(base, months, kern, scale_q, K)
                    load = PO.apply(base, plan, kern, scale_q)
                    rows.append({"hours": L, "target": target, "uptake": uptake, "per_month": K, "policy": "optimised",
                                 "notified_share": uptake * (1 if target == "all" else 0.2),
                                 **PO.summarise(base, load, months, plan, kern, L)})
                    plans.append({"hours": L, "target": target, "uptake": uptake, "per_month": K,
                                  "plan": ";".join(f"{d13[winter][d].date()}@{s_}" for d, s_ in plan)})
                # the trial's own winter calendar for this duration
                real = [(int(np.flatnonzero(d13[winter] == e.start.normalize())[0]), e.start.hour)
                        for e in ev13[(ev13.tariff == "High") & (ev13.hours == L)].itertuples() if e.start.normalize() in set(d13[winter])]
                load = PO.apply(base, real, kern, scale_q)
                rows.append({"hours": L, "target": target, "uptake": uptake, "per_month": round(len(real) / 4, 2), "policy": "trial calendar",
                             "notified_share": uptake * (1 if target == "all" else 0.2), **PO.summarise(base, load, months, real, kern, L)})
        print("policy", L, qscale, flush=True)
    pd.DataFrame(rows).to_csv(RES / "policy.csv", index=False)
    pd.DataFrame(plans).to_csv(RES / "policy_plans.csv", index=False)
    pd.DataFrame({"day": np.repeat(d13[winter].strftime("%Y-%m-%d"), 24), "hod": np.tile(np.arange(24), len(winter)),
                  "kw": base.reshape(-1)}).to_csv(RES / "feeder_base.csv", index=False)


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else "all"
    if cmd == "download":
        data.download()
    if cmd in ("build", "all"):
        from .build import build
        print(build(RAW, WORK, RES))
    if cmd in ("did", "all"):
        rscript("did.R", WORK / "panel.parquet", RES / "did.csv")
    if cmd in ("series", "all"):
        series(); profiles()
    if cmd in ("hetero", "all"):
        hetero()
    if cmd in ("baseline", "all"):
        baseline()
    if cmd in ("policy", "all"):
        policy()
    if cmd in ("export", "all"):
        from .export import export
        export(RES, Path(argv[1]) if len(argv) > 1 else RES / "site.json")


if __name__ == "__main__":
    main(sys.argv[1:])
