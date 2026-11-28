"""Writes tests/data/readings.csv: 4 households, two weeks of half-hourly readings in each of
2012 and 2013, with one planted case of each quality problem."""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(0)
rows = []
for hh, grp in (("H1", "ToU"), ("H2", "ToU"), ("H3", "Std"), ("H4", "Std")):
    for start in ("2012-03-05", "2013-03-04"):
        ts = pd.date_range(start, periods=14 * 48, freq="30min")
        kwh = np.round(0.1 + 0.2 * rng.random(len(ts)), 3)
        rows.append(pd.DataFrame({"hh": hh, "grp": grp, "ts": ts, "kwh": kwh}))
df = pd.concat(rows, ignore_index=True)
df.loc[(df.hh == "H1") & (df.ts == "2013-03-05 10:00"), "kwh"] = np.nan          # missing
df.loc[(df.hh == "H2") & (df.ts == "2013-03-05 11:00"), "kwh"] = -0.5            # negative
df.loc[(df.hh == "H3") & (df.ts == "2013-03-05 12:00"), "kwh"] = 25.0            # extreme
df.loc[(df.hh == "H4") & (df.ts.dt.date == pd.Timestamp("2013-03-06").date()), "kwh"] = 0.0   # zero day (48 rows)
dup = df[(df.hh == "H1") & (df.ts == "2013-03-07 09:00")]
df = pd.concat([df, dup], ignore_index=True)                                    # duplicate
df["ts"] = df["ts"].dt.strftime("%Y-%m-%d %H:%M:%S")
df.to_csv(Path(__file__).parent / "data" / "readings.csv", index=False)
