"""Full-data build: quality flags, analytic sample, household features and the hourly panel."""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from . import data, panel, quality

PEAK_HOURS = (16, 20)   # 16:00 to 20:00


def build(raw: Path, work: Path, results: Path) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='20GB'; SET enable_progress_bar=false")
    con.execute(f"SET temp_directory='{(work / 'tmp').as_posix()}'")
    src = f"'{(raw / 'lcl.parquet').as_posix()}'"

    clean_pq = (work / "clean.parquet").as_posix()
    if not (work / "clean.parquet").exists() or not (results / "quality_rules.csv").exists():
        quality.flagged(con, src)
        rules = quality.rule_counts(con)
        rules.to_csv(results / "quality_rules.csv", index=False)
        quality.clean(con)
        con.execute(f"COPY (SELECT * FROM clean) TO '{clean_pq}' (FORMAT parquet, COMPRESSION zstd)")
    con.execute(f"CREATE OR REPLACE VIEW clean AS SELECT * FROM '{clean_pq}'")

    cov = quality.coverage(con)
    elig = quality.eligible(cov)
    groups = (cov.groupby(["grp", "period"]).agg(households=("hh", "size"),
                                                 coverage_80=("coverage", lambda s: int((s >= 0.8).sum())))
              .reset_index())
    groups.to_csv(results / "coverage_by_group.csv", index=False)

    # Household features from the flat-rate months before the trial, July to December 2012
    con.register("elig", elig)
    feats = con.execute(f"""
      WITH d AS (
        SELECT c.hh, CAST(ts AS DATE) AS day, sum(kwh) AS day_kwh,
               sum(CASE WHEN hour(ts) >= {PEAK_HOURS[0]} AND hour(ts) < {PEAK_HOURS[1]} THEN kwh END) AS peak_kwh
        FROM clean c JOIN elig e USING (hh) WHERE ts >= TIMESTAMP '2012-07-01' AND ts < TIMESTAMP '2013-01-01' GROUP BY ALL)
      SELECT hh, avg(day_kwh) AS pre_daily_kwh, sum(peak_kwh) / sum(day_kwh) AS pre_peak_share,
             stddev(day_kwh) / avg(day_kwh) AS pre_daily_cv,
             avg(CASE WHEN month(day) IN (11, 12) THEN day_kwh END) / avg(CASE WHEN month(day) IN (7, 8) THEN day_kwh END) AS pre_winter_ratio,
             quantile_cont(day_kwh, 0.05) AS pre_daily_p05
      FROM d GROUP BY hh""").df()
    feats = elig.merge(feats, on="hh")
    feats["tou"] = (feats["grp"] == "ToU").astype(int)
    feats["pre_mean"] = feats["pre_daily_kwh"]
    tou = feats[feats.tou == 1]
    std_s = panel.stratified_sample(feats[feats.tou == 0], n=len(tou))
    feats["in_panel"] = feats["hh"].isin(set(tou.hh) | set(std_s.hh)).astype(int)
    feats.to_parquet(work / "households.parquet", index=False)

    # Hourly panel, complete hours only
    sel = feats.loc[feats.in_panel == 1, ["hh", "tou"]]
    con.register("sel", sel)
    cal = panel.with_placebo(panel.hourly_tariff(data.tariffs(raw)))
    con.register("cal", cal)
    wx = data.weather(raw)
    con.register("wx", wx)
    con.execute(f"""
      COPY (
        SELECT h.hh, s.tou, h.hour, h.kwh, coalesce(cal.tariff, 'Normal') AS tariff,
               CASE WHEN h.hour < TIMESTAMP '2013-01-01' THEN 'pre' WHEN h.hour < TIMESTAMP '2014-01-01' THEN 'trial' ELSE 'post' END AS period,
               wx.temp
        FROM (SELECT hh, date_trunc('hour', ts) AS hour, sum(kwh) AS kwh, count(*) AS n
              FROM clean c WHERE hh IN (SELECT hh FROM sel) AND ts >= TIMESTAMP '2012-07-02' AND ts < TIMESTAMP '2014-02-28' GROUP BY ALL) h
        JOIN sel s USING (hh)
        LEFT JOIN cal ON cal.hour = h.hour
        LEFT JOIN wx ON wx.hour = h.hour
        WHERE h.n = 2
      ) TO '{(work / 'panel.parquet').as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")
    n = con.execute(f"SELECT count(*), count(DISTINCT hh) FROM '{(work / 'panel.parquet').as_posix()}'").fetchone()
    summary = {"households_total": int(cov.hh.nunique()), "eligible_tou": int(len(tou)),
               "eligible_std": int((feats.tou == 0).sum()), "panel_std_sample": int(len(std_s)),
               "panel_rows": int(n[0]), "panel_households": int(n[1])}
    pd.Series(summary).to_csv(results / "sample.csv", header=["value"])
    return summary
