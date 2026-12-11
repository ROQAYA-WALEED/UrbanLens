"""Pure calculation functions. No agents, no LLM, no UI. Easy to unit-test."""
import numpy as np
import pandas as pd


def summary_stats(s: pd.Series) -> dict:
    s = s.dropna()
    if s.empty:
        return {}
    return {"n": int(s.size), "mean": float(s.mean()), "median": float(s.median()),
            "std": float(s.std(ddof=1)) if s.size > 1 else 0.0,
            "min": float(s.min()), "max": float(s.max())}


def find_hotspots(df: pd.DataFrame, z_threshold: float = 1.5) -> pd.DataFrame:
    """Cells whose temperature is >= z_threshold standard deviations above the mean."""
    t = df["temperature_c"]
    sd = t.std(ddof=1)
    z = (t - t.mean()) / sd if sd and not np.isnan(sd) else t * 0
    out = df.assign(z_temp=z.round(3))
    out["is_hotspot"] = out["z_temp"] >= z_threshold
    return out


def correlation(x: pd.Series, y: pd.Series, n_boot: int = 500, seed: int = 0, groups=None) -> dict:
    """Pearson r, Spearman rho, OLS slope, and a bootstrap 95% CI for r.

    If `groups` (spatial block ids, aligned with x) is given, the bootstrap resamples whole
    blocks instead of single cells. Neighbouring cells are alike, so resampling cells one by
    one makes the CI look far more certain than it is.
    """
    d = pd.concat([x.rename("a"), y.rename("b")], axis=1)
    if groups is not None:
        d["g"] = pd.Series(np.asarray(groups), index=x.index)
    d = d.dropna()
    n = len(d)
    if n < 5 or d["a"].std() == 0 or d["b"].std() == 0:
        return {"n": n, "valid": False}
    a, b = d["a"].to_numpy(), d["b"].to_numpy()
    r = float(np.corrcoef(a, b)[0, 1])
    rho = float(d[["a", "b"]].rank().corr().iloc[0, 1])
    slope, intercept = np.polyfit(a, b, 1)
    rng = np.random.default_rng(seed)
    boots = []
    if groups is not None and d["g"].nunique() >= 5:
        ids = d["g"].to_numpy()
        uniq = np.unique(ids)
        members = {g: np.where(ids == g)[0] for g in uniq}
        method = f"spatial block bootstrap ({len(uniq)} blocks)"
        for _ in range(n_boot):
            i = np.concatenate([members[g] for g in rng.choice(uniq, len(uniq))])
            if a[i].std() > 0 and b[i].std() > 0:
                boots.append(np.corrcoef(a[i], b[i])[0, 1])
    else:
        method = "cell bootstrap"
        for _ in range(n_boot):
            i = rng.integers(0, n, n)
            if a[i].std() > 0 and b[i].std() > 0:
                boots.append(np.corrcoef(a[i], b[i])[0, 1])
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
    return {"n": n, "valid": True, "pearson_r": r, "spearman_rho": rho, "r2": r ** 2,
            "slope": float(slope), "intercept": float(intercept),
            "ci_low": float(lo), "ci_high": float(hi), "ci_method": method}


def partial_correlation(df: pd.DataFrame, x: str, y: str, control: str) -> float | None:
    """Correlation of x and y after removing the linear effect of `control`."""
    d = df[[x, y, control]].dropna()
    if len(d) < 5:
        return None
    def resid(col):
        k, c = np.polyfit(d[control], d[col], 1)
        return d[col] - (k * d[control] + c)
    rx, ry = resid(x), resid(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def classify_land_cover(df: pd.DataFrame, dense_built: float = 0.6, green_quantile: float = 0.8,
                        min_green_ndvi: float = 0.2) -> pd.Series:
    """Rule-based classes (thresholds are documented assumptions).

    "Green" is relative to the city: NDVI at or above the city's 80th percentile (and at least 0.2).
    A fixed NDVI 0.5 cut-off almost never fires in dry cities and fires everywhere in wet ones.
    Cells outside the urban mask (column `is_urban`, if present) are labelled "Non-urban".
    """
    green_cut = None
    if "ndvi" in df and df["ndvi"].notna().any():
        green_cut = max(min_green_ndvi, float(df["ndvi"].quantile(green_quantile)))
    out = pd.Series("Mixed", index=df.index, dtype=object)
    if green_cut is not None:
        out[df["ndvi"] >= green_cut] = "Green / vegetated"
    if "built_up_fraction" in df:
        out[df["built_up_fraction"] >= dense_built] = "Dense built-up"
    if "is_urban" in df:
        out[~df["is_urban"].astype(bool)] = "Non-urban"
    return out


def pct_rank(s: pd.Series) -> pd.Series:
    """Percentile rank 0..1 (NaN stays NaN)."""
    return s.rank(pct=True, method="average")


def exposure(df_hot: pd.DataFrame) -> dict:
    """Population living in hot-spot cells (needs 'population' and 'is_hotspot')."""
    d = df_hot.dropna(subset=["population"])
    total = float(d["population"].sum())
    hot = float(d.loc[d["is_hotspot"], "population"].sum())
    return {"total_population": total, "hotspot_population": hot,
            "share_in_hotspots": hot / total if total else 0.0,
            "hotspot_area_share": float(d["is_hotspot"].mean()) if len(d) else 0.0}
