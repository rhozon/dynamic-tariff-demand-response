"""Downloads and conversion to Parquet.

The Low Carbon London smart meter file is one 8.5 GB CSV inside a zip compressed with Deflate64,
which Python's zipfile cannot read. Extract it with 7-Zip, Info-ZIP `unzip` or .NET
(System.IO.Compression), then convert it with `csv_to_parquet`, which streams it through DuckDB.
"""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import duckdb
import pandas as pd

RAW = Path(os.environ.get("DTR_DATA", Path.home() / "data" / "lcl"))
URLS = {
    "LCL-FullData.zip": "https://data.london.gov.uk/download/vqm0d/3527bf39-d93e-4071-8451-df2ade1ea4f2/LCL-FullData.zip",
    "Tariffs.xlsx": "https://data.london.gov.uk/download/vqm0d/14855047-44c2-4856-8a48-e5649200e6ce/Tariffs.xlsx",
}
WEATHER = ("https://archive-api.open-meteo.com/v1/archive?latitude=51.51&longitude=-0.13"
           "&start_date=2011-11-01&end_date=2014-02-28&hourly=temperature_2m&timezone=GMT")

PRICES = {"High": 67.20, "Normal": 11.76, "Low": 3.99}   # pence per kWh, dToU group in 2013
FLAT = 14.228                                            # pence per kWh, everyone else


def download(raw: Path = RAW) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        if not (raw / name).exists():
            urllib.request.urlretrieve(url, raw / name)
    if not (raw / "weather.json").exists():
        urllib.request.urlretrieve(WEATHER, raw / "weather.json")


def csv_to_parquet(csv: Path, out: Path, memory: str = "20GB") -> None:
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory}'")
    con.execute(f"""
    COPY (
      SELECT LCLid AS hh, trim(stdorToU) AS grp,
             CAST(strptime(substr(DateTime, 1, 19), '%Y-%m-%d %H:%M:%S') AS TIMESTAMP) AS ts,
             TRY_CAST(trim("KWH/hh (per half hour)") AS DOUBLE) AS kwh
      FROM read_csv('{csv.as_posix()}', header = true, all_varchar = true)
    ) TO '{out.as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")


def tariffs(raw: Path = RAW) -> pd.DataFrame:
    """2013 day-ahead price calendar, one row per half hour."""
    t = pd.read_excel(raw / "Tariffs.xlsx")
    t.columns = ["ts", "tariff"]
    t["ts"] = pd.to_datetime(t["ts"])
    return t


def weather(raw: Path = RAW) -> pd.DataFrame:
    """Hourly London temperature from the Open-Meteo archive."""
    h = json.loads((raw / "weather.json").read_text())["hourly"]
    return pd.DataFrame({"hour": pd.to_datetime(h["time"]), "temp": h["temperature_2m"]})
