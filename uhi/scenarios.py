"""Hypothetical scenario analysis ("what if we add vegetation?").

HOW IT WORKS (simple on purpose):
1. Fit a linear model temperature ~ ndvi + built_up_fraction on THIS dataset (ordinary least squares).
2. Apply the user's hypothetical change to the chosen cells.
3. Predicted temperature change = coefficient x change, added to each cell's current temperature.

IMPORTANT ASSUMPTION: this treats the data's associations as if they were causal effects. That is an
assumption, not a finding. Results are rough, data-specific estimates, never measured outcomes.
"""
import numpy as np
import pandas as pd
from . import analysis
from .model import predict_change

PREDICTORS = ["ndvi", "built_up_fraction"]
RANGES = {"ndvi": (-1.0, 1.0), "built_up_fraction": (0.0, 1.0)}


def fit_model(df: pd.DataFrame, predictors: list) -> dict:
    d = df[["temperature_c"] + predictors].dropna()
    n, k = len(d), len(predictors)
    if n < 30 or n <= k + 2:
        return {"ok": False, "reason": f"Too few complete rows ({n}) to fit a model."}
    X = np.column_stack([np.ones(n)] + [d[p].to_numpy() for p in predictors])
    y = d["temperature_c"].to_numpy()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (resid ** 2).sum() / ss_tot if ss_tot > 0 else 0.0
    try:
        cov = (resid @ resid / (n - k - 1)) * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(cov))[1:]
    except np.linalg.LinAlgError:
        return {"ok": False, "reason": "Predictors are perfectly collinear; model cannot be fitted."}
    return {"ok": True, "n": n, "r2": float(r2), "intercept": float(beta[0]),
            "coefs": dict(zip(predictors, map(float, beta[1:]))),
            "se": dict(zip(predictors, map(float, se)))}


def run_scenario(df: pd.DataFrame, ndvi_change: float = 0.0, built_change: float = 0.0,
                 scope: str = "hotspots", z_threshold: float = 1.5, method: str = "linear",
                 hot_mask: pd.Series | None = None, driver_model: dict | None = None) -> dict:
    """scope: 'hotspots' (change only hot-spot cells) or 'all' (every cell).

    method: 'linear' (straight line fitted here) or 'gbm' (gradient boosting from uhi.model,
    pass the fitted `driver_model`; falls back to linear if it is missing).
    hot_mask: hot-spot cells from the Temperature agent; if given, they are the cells changed under
    scope='hotspots', and the "hot" cut-off is the coolest of them (fixed at baseline).
    """
    changes = {"ndvi": ndvi_change, "built_up_fraction": built_change}
    used = [p for p in PREDICTORS if p in df.columns and df[p].notna().any()]
    if not used:
        return {"ok": False, "reason": "Need an ndvi or built_up_fraction column for scenarios."}
    ignored = [p for p, v in changes.items() if v and p not in used]
    model = fit_model(df, used)
    if not model["ok"]:
        return model

    hot = analysis.find_hotspots(df, z_threshold)
    t = hot["temperature_c"]
    if hot_mask is not None and bool(hot_mask.any()):
        hot["is_hotspot"] = hot_mask.reindex(hot.index).fillna(False).astype(bool)
        # hot-spot clusters (Gi*) have no single temperature cut-off; use the median temperature of
        # the baseline hot-spot cells and count cells above it before AND after with the same rule
        threshold_c = float(t[hot["is_hotspot"]].median())            # FIXED at baseline value
    else:
        threshold_c = float(t.mean() + z_threshold * t.std(ddof=1))   # FIXED at baseline value
    target = hot["is_hotspot"] if scope == "hotspots" else pd.Series(True, index=hot.index)

    dT = pd.Series(0.0, index=hot.index)
    eff_mean = {}
    new_df = hot.copy()
    for p in used:
        lo, hi = RANGES[p]
        cur = hot[p]
        new = (cur + changes[p]).clip(lo, hi)
        eff = (new - cur).where(target & cur.notna(), 0.0)          # change actually applied
        new_df[p] = cur + eff
        eff_mean[p] = float(eff.mean())
        dT = dT + model["coefs"][p] * eff

    used_model = "linear"
    dm = driver_model if (driver_model and driver_model.get("ok")) else None
    if method == "gbm" and dm is not None:
        # cells outside `target` are unchanged, so their predicted change is exactly 0
        pred = predict_change(dm, hot, new_df, "gbm")
        dT = pd.Series(pred["dT"], index=hot.index).where(target, 0.0)
        corners = list(pred["range"])          # spread of the mean change across CV fold models
        used_model = "gradient boosting"
    else:
        # rough range: each coefficient at +/-1.96 standard errors (ignores covariance)
        corners = []
        for signs in np.array(np.meshgrid(*[[-1, 1]] * len(used))).T.reshape(-1, len(used)):
            corners.append(sum((model["coefs"][p] + s * 1.96 * model["se"][p]) * eff_mean[p]
                               for p, s in zip(used, signs)))

    scen_t = t + dT
    scen_hot = scen_t >= threshold_c
    base_hot = hot["is_hotspot"]
    if hot_mask is not None and bool(hot_mask.any()):
        urban = hot["is_urban"].astype(bool) if "is_urban" in hot else pd.Series(True, index=hot.index)
        base_hot = (t >= threshold_c) & urban          # same counting rule before and after
        scen_hot &= urban                              # hot cells are only counted inside the city
    out = {
        "ok": True, "model": model, "model_used": used_model, "scope": scope, "changes": changes,
        "ignored": ignored,
        "threshold_c": threshold_c,
        "mean_before": float(t.mean()), "mean_after": float(scen_t.mean()),
        "mean_change": float(dT.mean()), "mean_change_range": (float(min(corners)), float(max(corners))),
        "hot_before": int(base_hot.sum()), "hot_after": int(scen_hot.sum()),
        "cells_changed": int((dT != 0).sum()),
    }
    if "population" in df.columns and df["population"].notna().any():
        pop = df["population"]
        out["pop_hot_before"] = float(pop[base_hot].sum())
        out["pop_hot_after"] = float(pop[scen_hot].sum())
    corr = df[used].corr().iloc[0, 1] if len(used) == 2 else 0.0
    out["assumptions"] = [
        "HYPOTHETICAL: not a measurement or forecast.",
        "Treats statistical associations in this dataset as causal effects (an assumption).",
        (f"Gradient-boosting model (n={dm['n']}, spatial-CV R²={dm['cv']['gbm']['r2']:.2f}); range = spread across "
         "cross-validation models." if used_model == "gradient boosting" else
         f"Straight-line model fitted on n={model['n']} cells, R²={model['r2']:.2f}."),
        "Effects outside the observed data range are unreliable.",
        f"'Hot' cells = cells at or above {threshold_c:.2f} °C, fixed at the baseline value.",
        "Ignores wind, anthropogenic heat, building height, irrigation, seasonal change and spill-over to neighbours.",
    ]
    if abs(corr) > 0.7:
        out["assumptions"].append(f"NDVI and built-up share overlap strongly (r={corr:.2f}); "
                                  "their separate coefficients are uncertain.")
    if ignored:
        out["assumptions"].append(f"Ignored (no data column): {', '.join(ignored)}.")
    return out
