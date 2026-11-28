# Household response to a dynamic electricity tariff

How much London households cut their electricity use when told a day ahead that the price of the
next hours will be High (67.20 p/kWh) or Low (3.99 p/kWh) instead of Normal (11.76 p/kWh), who
responds, how far demand-response baselines are off, and which calendar of High events cuts the
winter peak of a neighbourhood feeder. Data: the Low Carbon London dynamic time-of-use trial of
2013, 167.9 million half-hourly smart meter readings of 5,566 households (UK Power Networks,
London Datastore, CC BY 4.0), with hourly temperature from Open-Meteo (CC BY 4.0).

Case study page, with an interactive app:
<https://rhozon.github.io/portfolio/dynamic-electricity-pricing.html>

## What is in it

| Part | Module | What it answers |
|---|---|---|
| Data and quality | `dtr/data.py`, `dtr/quality.py`, `dtr/build.py` | Download, Parquet via DuckDB, one flag per quality rule, coverage, the hourly panel |
| Calendar | `dtr/panel.py` | 2013 price events and their placebo copies in Jul-Dec 2012 and Jan-Feb 2014 |
| Difference in differences | `r/did.R` | `fixest`, household x hour x period and date x hour fixed effects, clustered by household |
| Event study | `dtr/event.py` | Response hour by hour around each event, by month, quarter and start time, household bootstrap |
| Who responds | `dtr/hetero.py`, `r/grf.R` | Causal forest on pre-trial features, calibration, targeting, bills by group |
| Baselines | `dtr/baseline.py` | "10 of 10", same-day adjusted, LightGBM trained on flat-rate households |
| Calendar design | `dtr/policy.py` | Integer program (PuLP) choosing High events to cut monthly feeder peaks |
| Export | `dtr/export.py` | `results/site.json` for the page |

## Results (from `results/`)

| | |
|---|---|
| Households in the analysis: dynamic / flat-rate comparison | 878 / 880 (of 3,345 eligible) |
| Response in a High hour (fixest, 95% CI) | -28.4 W (-33.8 to -23.0), -5.0% in logs |
| Response in a Low hour | +16.3 W (+10.1 to +22.5), +3.3% |
| Implied elasticity, High / Low | -0.030 / -0.030 |
| Placebo, Jul-Dec 2012: High / Low | -2.3 W (-10.9 to +6.3) / -7.1 W (-14.7 to +0.4) |
| Placebo, Jan-Feb 2014: High / Low | +2.0 W / +2.0 W |
| High response, January and February / June to September | about -56 W / close to zero |
| Causal forest: mean effect / calibration of the predicted difference | -25.9 W / 0.43 (SE 0.38) |
| Response, lowest / highest fifth of pre-trial consumption | -9 W / -47 W |
| Dynamic households paying less than on the flat rate (before the safety net) | 86% |
| High-hour response by baseline: "10 of 10" / same-day adjusted / LightGBM | -24.5 / -14.7 / -31.9 W |
| Feeder of 200 homes, 4 optimised 6-hour events a month, everyone on the tariff | mean monthly peak -10.1 kW (4.7%) |
| Same feeder with the trial's own calendar | -1.8 kW |

The dynamic group volunteered and had a bill safety net, so the response is for volunteers who
could not lose money. Only the three observed prices are used. The Acorn group of each household
is not in the public file.

## Run it

```bash
pip install -e ".[dev]"
pytest -v
python -m dtr.cli download      # files into DTR_DATA (default ~/data/lcl)
# the zip uses Deflate64: extract LCL-FullData.csv with 7-Zip, Info-ZIP unzip or .NET, then
python -c "from pathlib import Path; from dtr.data import csv_to_parquet as c; c(Path('LCL-FullData.csv'), Path('lcl.parquet'))"
python -m dtr.cli all           # needs R with fixest, grf, arrow and data.table
```

Tests run on a small synthetic fixture in `tests/data/` and on the exported tables, without the
full data.

## License

MIT. Rodrigo Hermont Ozon. Data: UK Power Networks (London Datastore), CC BY 4.0; Open-Meteo, CC BY 4.0.
