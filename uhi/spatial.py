"""Spatial helpers: urban mask, rural reference, Getis-Ord Gi*, spatial blocks.

Why this exists: a citywide z-score treats every cell the same. In dry cities (Cairo, Riyadh,
Phoenix) bare desert around the city heats up more than streets by day, so the "hottest" cells
are often empty land. Here we
  1. keep hot-spot detection inside the built-up area (urban mask),
  2. measure heat against nearby rural land (surface urban heat island, SUHI),
  3. look for CLUSTERS of hot cells with the Getis-Ord Gi* statistic instead of single hot cells,
  4. group cells into spatial blocks so bootstrap CIs and cross-validation respect the fact
     that neighbouring cells are alike (spatial autocorrelation).
"""
import numpy as np
import pandas as pd

try:
    from scipy.spatial import cKDTree
except ImportError:  # pragma: no cover - scipy is in requirements, fallback keeps small data working
    cKDTree = None

EARTH_R = 6_371_000.0

# Defaults (documented assumptions, overridable from the UI / config)
URBAN_MIN_BUILT = 0.20      # a cell is "urban" if >= 20 % of it is built-up
RURAL_MAX_BUILT = 0.05      # a cell is "rural reference" if < 5 % built-up ...
RURAL_MIN_NDVI = -0.05      # ... and not open water (water NDVI is negative)
MIN_RURAL_CELLS = 10


def to_xy_m(lat, lon) -> np.ndarray:
    """Local equirectangular projection to metres (accurate enough at city scale)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    lat0 = np.deg2rad(np.nanmean(lat))
    x = np.deg2rad(lon - np.nanmean(lon)) * np.cos(lat0) * EARTH_R
    y = np.deg2rad(lat - np.nanmean(lat)) * EARTH_R
    return np.column_stack([x, y])


def cell_spacing_m(xy: np.ndarray) -> float:
    """Median distance to the nearest other cell (the grid resolution)."""
    if len(xy) < 2:
        return float("nan")
    if cKDTree is not None:
        d, _ = cKDTree(xy).query(xy, k=2)
        return float(np.median(d[:, 1]))
    diff = xy[:, None, :] - xy[None, :, :]
    d = np.sqrt((diff ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(1)))


def urban_mask(df: pd.DataFrame, min_built: float = URBAN_MIN_BUILT) -> pd.Series:
    """True where the cell counts as urban. Without a built-up column every cell is urban."""
    if "built_up_fraction" not in df or df["built_up_fraction"].notna().sum() == 0:
        return pd.Series(True, index=df.index)
    return df["built_up_fraction"].fillna(0) >= min_built


def rural_mask(df: pd.DataFrame, max_built: float = RURAL_MAX_BUILT,
               min_ndvi: float = RURAL_MIN_NDVI) -> pd.Series:
    if "built_up_fraction" not in df or df["built_up_fraction"].notna().sum() == 0:
        return pd.Series(False, index=df.index)
    m = df["built_up_fraction"] < max_built
    if "ndvi" in df:
        m &= df["ndvi"].fillna(0) >= min_ndvi
    return m & df["temperature_c"].notna()


def heat_reference(df: pd.DataFrame, urban: pd.Series, rural: pd.Series) -> dict:
    """Reference temperature for the heat anomaly.

    Uses the rural mean when enough rural cells exist (classic SUHI), otherwise the urban median.
    """
    t = df["temperature_c"]
    urban_mean = float(t[urban].mean())
    if rural.sum() >= MIN_RURAL_CELLS:
        ref = float(t[rural].mean())
        return {"kind": "rural", "reference_c": ref, "n_rural": int(rural.sum()),
                "urban_mean_c": urban_mean, "suhi_c": urban_mean - ref}
    return {"kind": "urban_median", "reference_c": float(t[urban].median()), "n_rural": int(rural.sum()),
            "urban_mean_c": urban_mean, "suhi_c": None}


def neighbours(xy: np.ndarray, radius: float) -> list:
    """Indices of cells within `radius` metres of each cell (including itself)."""
    if cKDTree is not None:
        return cKDTree(xy).query_ball_point(xy, r=radius)
    diff = xy[:, None, :] - xy[None, :, :]
    d = np.sqrt((diff ** 2).sum(-1))
    return [list(np.where(row <= radius)[0]) for row in d]


def getis_ord_gi_star(values: np.ndarray, xy: np.ndarray, radius: float) -> np.ndarray:
    """Getis-Ord Gi* z-scores with binary distance-band weights (self included).

    Gi* = (sum_j w_ij x_j - mean * W_i) / (S * sqrt((n * W_i - W_i^2) / (n - 1)))
    where W_i = number of neighbours (binary weights, so sum w^2 = W_i).
    z >= 1.96 means a statistically significant hot cluster at the 95 % level (before
    correcting for multiple testing - see `fdr_threshold`).
    """
    x = np.asarray(values, float)
    n = len(x)
    out = np.full(n, np.nan)
    if n < 3:
        return out
    mean, s = x.mean(), np.sqrt((x ** 2).mean() - x.mean() ** 2)
    if s == 0:
        return np.zeros(n)
    for i, nb in enumerate(neighbours(xy, radius)):
        w = len(nb)
        denom = s * np.sqrt(max(n * w - w * w, 0) / (n - 1))
        out[i] = (x[nb].sum() - mean * w) / denom if denom > 0 else 0.0
    return out


def fdr_threshold(z: np.ndarray, alpha: float = 0.05) -> float:
    """Benjamini-Hochberg cut-off for one-sided hot-spot z-scores (returns +inf if none pass)."""
    from math import erfc, sqrt
    z = np.asarray(z, float)
    z = z[~np.isnan(z)]
    if z.size == 0:
        return float("inf")
    p = np.array([0.5 * erfc(v / sqrt(2)) for v in z])     # one-sided p-value
    order = np.argsort(p)
    ranked = p[order]
    ok = ranked <= alpha * (np.arange(1, len(p) + 1) / len(p))
    if not ok.any():
        return float("inf")
    return float(z[order][np.where(ok)[0].max()])


def spatial_blocks(xy: np.ndarray, block_m: float) -> np.ndarray:
    """Integer block id for each cell (square blocks of block_m metres)."""
    bx = np.floor((xy[:, 0] - xy[:, 0].min()) / block_m).astype(int)
    by = np.floor((xy[:, 1] - xy[:, 1].min()) / block_m).astype(int)
    return bx * 100_000 + by


def add_spatial_columns(df: pd.DataFrame, gi_radius_cells: float = 1.5,
                        block_cells: float = 5.0, urban_min_built: float = URBAN_MIN_BUILT) -> tuple:
    """Return (df with x_m, y_m, is_urban, is_rural, block_id) and a dict of settings used."""
    out = df.copy()
    xy = to_xy_m(out["lat"], out["lon"])
    spacing = cell_spacing_m(xy)
    out["x_m"], out["y_m"] = xy[:, 0], xy[:, 1]
    out["is_urban"] = urban_mask(out, urban_min_built).to_numpy()
    out["is_rural"] = rural_mask(out).to_numpy()
    block_m = spacing * block_cells if np.isfinite(spacing) and spacing > 0 else 1.0
    out["block_id"] = spatial_blocks(xy, block_m)
    return out, {"cell_spacing_m": spacing, "gi_radius_m": spacing * gi_radius_cells,
                 "block_m": block_m, "urban_min_built": urban_min_built}
