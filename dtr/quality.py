"""Data quality rules, one flag per rule, on the half-hourly readings.

Every function takes a DuckDB connection and the name of a table or Parquet path with columns
hh, grp, ts, kwh, so the same SQL runs on the full file and on the small fixture in tests/.
"""
from __future__ import annotations

import duckdb
import pandas as pd

EXTREME_KWH = 10.0     # kWh in half an hour = 20 kW sustained, beyond a domestic supply
MIN_COVERAGE = 0.80    # share of half hours present in each period below


def flagged(con: duckdb.DuckDBPyConnection, src: str) -> str:
    """Create view `flagged`: one row per reading with a boolean per rule."""
    con.execute(f"""
    CREATE OR REPLACE VIEW flagged AS
    WITH r AS (
      SELECT *, row_number() OVER (PARTITION BY hh, ts ORDER BY kwh NULLS LAST) AS k,
             count(*) OVER (PARTITION BY hh, ts) AS n_same
      FROM {src}
    ), d AS (
      SELECT hh, CAST(ts AS DATE) AS day, max(kwh) AS day_max FROM {src} GROUP BY ALL
    )
    SELECT r.hh, r.grp, r.ts, r.kwh,
           r.k > 1                        AS f_duplicate,
           r.kwh IS NULL                  AS f_missing,
           coalesce(r.kwh < 0, false)     AS f_negative,
           coalesce(r.kwh > {EXTREME_KWH}, false) AS f_extreme,
           coalesce(d.day_max = 0, false) AS f_zero_day,
           minute(r.ts) NOT IN (0, 30)    AS f_off_grid
    FROM r JOIN d ON r.hh = d.hh AND CAST(r.ts AS DATE) = d.day""")
    return "flagged"


def rule_counts(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    rules = ["f_duplicate", "f_missing", "f_negative", "f_extreme", "f_zero_day", "f_off_grid"]
    sel = ", ".join(f"sum({r}::INT) AS {r}" for r in rules)
    row = con.execute(f"SELECT count(*) AS readings, {sel} FROM flagged").df().iloc[0]
    return pd.DataFrame({"rule": ["readings"] + rules, "rows": [int(row[c]) for c in ["readings"] + rules]})


def clean(con: duckdb.DuckDBPyConnection) -> str:
    """Create view `clean`: readings that pass every rule."""
    con.execute("""CREATE OR REPLACE VIEW clean AS
      SELECT hh, grp, ts, kwh FROM flagged
      WHERE NOT (f_duplicate OR f_missing OR f_negative OR f_extreme OR f_zero_day OR f_off_grid)""")
    return "clean"


PERIODS = {"pre": ("2012-07-01", "2013-01-01"), "trial": ("2013-01-01", "2014-01-01"), "post": ("2014-01-01", "2014-02-28")}


def coverage(con: duckdb.DuckDBPyConnection, periods: dict = PERIODS) -> pd.DataFrame:
    """Share of each period's half hours with a clean reading, per household and period."""
    parts = []
    for name, (a, b) in periods.items():
        n = int((pd.Timestamp(b) - pd.Timestamp(a)) / pd.Timedelta(minutes=30))
        parts.append(f"""SELECT hh, any_value(grp) AS grp, '{name}' AS period, count(*) / {n}::DOUBLE AS coverage
          FROM clean WHERE ts >= TIMESTAMP '{a}' AND ts < TIMESTAMP '{b}' GROUP BY hh""")
    return con.execute(" UNION ALL ".join(parts)).df()


def eligible(cov: pd.DataFrame, periods=tuple(PERIODS), threshold: float = MIN_COVERAGE) -> pd.DataFrame:
    """Households with coverage >= threshold in every period listed."""
    w = cov.pivot_table(index=["hh", "grp"], columns="period", values="coverage").reindex(columns=list(periods)).fillna(0)
    ok = (w >= threshold).all(axis=1)
    return w[ok].reset_index()[["hh", "grp"]]
