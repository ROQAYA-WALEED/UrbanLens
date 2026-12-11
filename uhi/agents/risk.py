"""Heat-risk agent: one 0-100 score per urban cell = hazard x exposure x vulnerability.

  hazard        percentile rank of the heat anomaly among urban cells (hotter = higher)
                (if night-time LST exists, the average of day and night ranks: night heat
                 matters most for health)
  exposure      percentile rank of population among urban cells
  vulnerability optional column `vulnerability` (0..1, e.g. share of elderly / poverty index)
Score = 100 x geometric mean of the available components. The geometric mean means a cell must
be high on ALL components to score high (hot but empty desert scores low).
Classes: Very high >= 80, High 60-80, Moderate 40-60, Low < 40.
Percentile ranks make the score relative to the city, so it is comparable across datasets with
different units and climates, but NOT an absolute danger level.
"""
import numpy as np
import pandas as pd
from .base import BaseAgent, AgentResult
from .. import analysis

BINS = [-0.1, 40, 60, 80, 100.1]
LABELS = ["Low", "Moderate", "High", "Very high"]


def risk_scores(df: pd.DataFrame) -> tuple:
    urban = df["is_urban"] if "is_urban" in df else pd.Series(True, index=df.index)
    u = df[urban]
    comps = {}
    hz = analysis.pct_rank(u["heat_anomaly_c"] if "heat_anomaly_c" in u else u["temperature_c"])
    if "lst_night_c" in u and u["lst_night_c"].notna().mean() > 0.5:
        hz = (hz + analysis.pct_rank(u["lst_night_c"]).fillna(hz)) / 2
    comps["hazard"] = hz
    if "population" in u and u["population"].notna().any():
        comps["exposure"] = analysis.pct_rank(u["population"])
    if "vulnerability" in u and u["vulnerability"].notna().any():
        comps["vulnerability"] = u["vulnerability"].clip(0, 1)
    c = pd.DataFrame(comps).clip(lower=0.01)               # avoid log(0)
    score = 100 * np.exp(np.log(c).mean(axis=1, skipna=True))
    out = df.copy()
    for k, v in comps.items():
        out[f"risk_{k}"] = v
    out["risk_score"] = score
    out["risk_class"] = pd.cut(out["risk_score"], BINS, labels=LABELS).astype(object)
    out.loc[~urban, "risk_class"] = "Non-urban"
    return out, list(comps)


class RiskAgent(BaseAgent):
    name, role = "RiskAgent", "Combined heat-risk score (hazard x exposure x vulnerability)"
    requires = ["TemperatureAgent"]

    def run(self, bundle, results):
        df = results["TemperatureAgent"].findings["hot_df"]
        out, comps = risk_scores(df)
        counts = out["risk_class"].value_counts().to_dict()
        cols = ["cell_id", "lat", "lon", "risk_score", "temperature_c"] + \
               [c for c in ("population",) if c in out]
        top = out.dropna(subset=["risk_score"]).sort_values("risk_score", ascending=False).head(10)[cols]
        warns = []
        if "exposure" not in comps:
            warns.append("No population column: risk score uses heat only.")
        if "vulnerability" not in comps:
            warns.append("No vulnerability column (age, income, health): score covers heat and people only.")
        evidence = [f"components used: {', '.join(comps)}",
                    f"{counts.get('Very high', 0)} very-high and {counts.get('High', 0)} high-risk urban cells"]
        return AgentResult(self.name, "ok",
                           f"Risk score computed for {int(out['risk_score'].notna().sum())} urban cells "
                           f"({counts.get('Very high', 0)} very high).",
                           {"risk_df": out, "components": comps, "class_counts": counts,
                            "top_cells": top.round(3).to_dict("records")}, evidence, warns)
