"""JSON for the case page app, built only from the tables in results/."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .data import FLAT, PRICES


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return None if math.isnan(x) or math.isinf(x) else round(x, 6)
    return x


def export(res: Path, out: Path) -> dict:
    did = pd.read_csv(res / "did.csv")
    D = {"prices": PRICES, "flat": FLAT}
    D["sample"] = pd.read_csv(res / "sample.csv", index_col=0)["value"].to_dict()
    D["quality"] = pd.read_csv(res / "quality_rules.csv").set_index("rule")["rows"].to_dict()
    D["did"] = {y: {r.term: {"coef": r.coef, "se": r.se, "lo": r.lo, "hi": r.hi} for r in g.itertuples()}
                for y, g in did.groupby("outcome")}
    lg = D["did"]["lkwh"]
    D["elasticity"] = {"high": lg["high_trial"]["coef"] / math.log(PRICES["High"] / PRICES["Normal"]),
                       "low": lg["low_trial"]["coef"] / math.log(PRICES["Low"] / PRICES["Normal"])}
    s = pd.read_csv(res / "series.csv")
    s = s[s.outcome == "kwh"]
    D["series"] = {k: [{"estimate": r.estimate, "term": r.term, "coef": r.coef, "lo": r.lo, "hi": r.hi}
                       for r in g.itertuples()] for k, g in s.groupby("kind")}
    p = pd.read_csv(res / "profiles.csv")
    prof = []
    for (pat, season, band), g in p.groupby(["pattern", "season", "band"]):
        t = g[g.tou == 1].sort_values("hod")["kwh"].tolist()
        u = g[g.tou == 0].sort_values("hod")["kwh"].tolist()
        if len(t) == 24 and len(u) == 24:
            prof.append({"pattern": pat, "season": season, "band": band, "days": int(g["days"].iloc[0]), "tou": t, "std": u})
    D["profiles"] = prof
    D["who"] = pd.read_csv(res / "who_responds.csv").to_dict("records")
    D["tau_hist"] = pd.read_csv(res / "tau_hist.csv").to_dict("records")
    D["targeting"] = pd.read_csv(res / "targeting.csv").to_dict("records")
    D["forest"] = pd.read_csv(res / "forest_summary.csv").set_index("term")["value"].to_dict()
    D["bills"] = pd.read_csv(res / "bills_summary.csv", index_col=0)["value"].to_dict()
    D["baseline_errors"] = pd.read_csv(res / "baseline_errors.csv").to_dict("records")
    D["baseline_response"] = pd.read_csv(res / "baseline_response.csv").to_dict("records")
    D["policy"] = pd.read_csv(res / "policy.csv").to_dict("records")
    D = _clean(D)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(D, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return D
