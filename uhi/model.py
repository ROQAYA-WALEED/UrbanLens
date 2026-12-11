"""Driver model: which surface factors explain temperature, tested honestly.

- Compares a straight-line model (baseline) with gradient boosting (captures thresholds and
  interactions, e.g. vegetation cools more where it is dense).
- Scores both with SPATIAL cross-validation: cells are grouped into blocks of ~5 x 5 cells and
  whole blocks are held out, so the model is tested on areas it has not seen. Ordinary random
  splits leak information between neighbouring cells and overstate accuracy.
- Driver importance = permutation importance on the held-out blocks (how much the error grows
  when a factor is shuffled).
Needs scikit-learn. Everything returns {"ok": False, "reason": ...} instead of raising.
"""
import numpy as np
import pandas as pd

from .data import PREDICTORS

try:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.inspection import permutation_importance
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    SKLEARN = True
except ImportError:  # pragma: no cover
    SKLEARN = False

MIN_ROWS = 100


def available_predictors(df: pd.DataFrame) -> list:
    return [p for p in PREDICTORS if p in df.columns and df[p].notna().mean() >= 0.5 and df[p].std() > 0]


def _gbm(seed):
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=10, l2_regularization=1.0, random_state=seed)


def _linear():
    return make_pipeline(SimpleImputer(strategy="median"), LinearRegression())


def _metrics(y, pred):
    resid = y - pred
    ss_tot = ((y - y.mean()) ** 2).sum()
    return {"r2": float(1 - (resid ** 2).sum() / ss_tot) if ss_tot > 0 else 0.0,
            "mae": float(np.abs(resid).mean()), "rmse": float(np.sqrt((resid ** 2).mean()))}


def fit_driver_model(df: pd.DataFrame, predictors: list | None = None, groups=None,
                     n_splits: int = 5, seed: int = 0) -> dict:
    if not SKLEARN:
        return {"ok": False, "reason": "scikit-learn is not installed (pip install scikit-learn)."}
    predictors = predictors or available_predictors(df)
    if not predictors:
        return {"ok": False, "reason": "No predictor columns (e.g. ndvi, built_up_fraction)."}
    d = df.dropna(subset=["temperature_c"])
    d = d[d[predictors].notna().any(axis=1)]
    if len(d) < MIN_ROWS:
        return {"ok": False, "reason": f"Too few rows ({len(d)}) for the driver model; need {MIN_ROWS}."}
    X, y = d[predictors].to_numpy(float), d["temperature_c"].to_numpy(float)
    if groups is not None:
        g = pd.Series(np.asarray(groups), index=df.index).loc[d.index].to_numpy()
    else:
        g = np.arange(len(d)) // 25
    n_groups = len(np.unique(g))
    k = min(n_splits, n_groups)
    if k < 2:
        return {"ok": False, "reason": "Not enough spatial blocks for cross-validation."}
    oof = {"linear": np.full(len(y), np.nan), "gbm": np.full(len(y), np.nan)}
    fold_models, imps = [], []
    for train, test in GroupKFold(n_splits=k).split(X, y, g):
        lin = _linear().fit(X[train], y[train])
        gbm = _gbm(seed).fit(X[train], y[train])
        oof["linear"][test] = lin.predict(X[test])
        oof["gbm"][test] = gbm.predict(X[test])
        fold_models.append(gbm)
        if len(test) >= 20:
            pi = permutation_importance(gbm, X[test], y[test], n_repeats=5, random_state=seed,
                                        scoring="neg_mean_absolute_error")
            imps.append(pi.importances_mean)
    cv = {name: _metrics(y, p) for name, p in oof.items()}
    best = "gbm" if cv["gbm"]["mae"] < cv["linear"]["mae"] else "linear"
    imp = np.mean(imps, axis=0) if imps else np.zeros(len(predictors))
    importance = sorted(({"driver": p, "mae_increase_c": float(v)} for p, v in zip(predictors, imp)),
                        key=lambda r: -r["mae_increase_c"])
    full = {"linear": _linear().fit(X, y), "gbm": _gbm(seed).fit(X, y)}
    lin_coefs = dict(zip(predictors, map(float, full["linear"][-1].coef_)))
    return {"ok": True, "n": len(y), "predictors": predictors, "n_blocks": n_groups, "folds": k,
            "cv": cv, "best": best, "importance": importance, "linear_coefs": lin_coefs,
            "full_models": full, "fold_models": fold_models}


def predict_change(model: dict, df_old: pd.DataFrame, df_new: pd.DataFrame, which: str = "gbm") -> dict:
    """Predicted temperature change per cell (new - old), plus a range across CV fold models."""
    P = model["predictors"]
    Xo, Xn = df_old[P].to_numpy(float), df_new[P].to_numpy(float)
    if which == "linear":
        m = model["full_models"]["linear"]
        return {"dT": m.predict(Xn) - m.predict(Xo), "range": None}
    dT = model["full_models"]["gbm"].predict(Xn) - model["full_models"]["gbm"].predict(Xo)
    fold_means = [float(np.mean(f.predict(Xn) - f.predict(Xo))) for f in model["fold_models"]]
    return {"dT": dT, "range": (min(fold_means), max(fold_means))}
