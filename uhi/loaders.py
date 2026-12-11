"""Load REAL datasets (CSV / GeoJSON), map columns, clean values.

Nothing here invents data: values that look impossible are set to NaN and
reported in bundle.notes, so the Validation agent can show them.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .data import DataBundle, REQUIRED

ALIASES = {
    "cell_id": ["cell_id", "id", "fid", "objectid"],
    "lat": ["lat", "latitude", "y"],
    "lon": ["lon", "lng", "long", "longitude", "x"],
    "temperature_c": ["temperature_c", "temp_c", "lst_c", "lst", "temperature", "temp"],
    "ndvi": ["ndvi"],
    "built_up_fraction": ["built_up_fraction", "built_up", "builtup", "built", "impervious"],
    "population": ["population", "pop", "pop_count", "population_count"],
    "albedo": ["albedo", "surface_albedo"],
    "building_height_m": ["building_height_m", "building_height", "bldg_height", "height_m"],
    "water_distance_m": ["water_distance_m", "dist_water_m", "water_distance", "distance_to_water"],
    "elevation_m": ["elevation_m", "elevation", "elev", "dem"],
    "lst_night_c": ["lst_night_c", "night_lst", "lst_night", "temperature_night_c"],
    "vulnerability": ["vulnerability", "vulnerability_index", "svi"],
}
# Plausible ranges: values outside become missing and are reported.
RANGES = {"albedo": (0, 1), "building_height_m": (0, 1000), "water_distance_m": (0, 1e6),
          "elevation_m": (-500, 9000), "lst_night_c": (-60, 90)}
NUMERIC = ["lat", "lon", "temperature_c", "ndvi", "built_up_fraction", "population",
           "albedo", "building_height_m", "water_distance_m", "elevation_m", "lst_night_c", "vulnerability"]


def suggest_mapping(columns) -> dict:
    """Guess which uploaded column matches each target name (None if no guess)."""
    low = {str(c).lower().strip(): c for c in columns}
    return {t: next((low[a] for a in names if a in low), None) for t, names in ALIASES.items()}


DATA_EXTS = (".csv", ".tsv", ".txt", ".geojson", ".json", ".xlsx", ".xls")


def read_table(file, name: str) -> pd.DataFrame:
    """Read CSV / TSV / TXT, Excel (first sheet), or GeoJSON (points, or polygons -> centroids)."""
    ext = Path(name).suffix.lower()
    if ext == ".csv":
        return pd.read_csv(file)
    if ext in (".tsv", ".txt"):
        return pd.read_csv(file, sep=None, engine="python")      # detects tab / comma / semicolon
    if ext in (".xlsx", ".xls"):
        try:
            return pd.read_excel(file)
        except ImportError as exc:
            raise ValueError("Reading Excel needs openpyxl:  pip install openpyxl") from exc
    if ext in (".geojson", ".json"):
        return _read_geojson(file)
    raise ValueError(f"Unsupported file type: {ext} (use {', '.join(DATA_EXTS)})")


def _read_geojson(file) -> pd.DataFrame:
    try:
        import geopandas as gpd
        gdf = gpd.read_file(file)
        if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs(4326)
        # centroid in a projected CRS is more accurate than in degrees
        cent = gdf.to_crs(3857).geometry.centroid.to_crs(4326)
        out = pd.DataFrame(gdf.drop(columns="geometry"))
        out["lon"], out["lat"] = cent.x.values, cent.y.values
        return out
    except ImportError:
        # fallback without geopandas: POINT features only
        if hasattr(file, "seek"):
            file.seek(0)
        raw = file.read() if hasattr(file, "read") else open(file, "rb").read()
        gj = json.loads(raw)
        rows = []
        for f in gj.get("features", []):
            g = f.get("geometry") or {}
            if g.get("type") != "Point":
                raise ValueError("Install geopandas to read polygon GeoJSON (only Point works without it).")
            rows.append({**(f.get("properties") or {}), "lon": g["coordinates"][0], "lat": g["coordinates"][1]})
        return pd.DataFrame(rows)


def clean(df: pd.DataFrame, temperature_unit: str = "C") -> tuple:
    """Standardise units and ranges. Returns (clean_df, notes)."""
    df, notes = df.copy(), []
    for c in NUMERIC:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    n0 = len(df)
    df = df[df["lat"].between(-90, 90) & df["lon"].between(-180, 180)]
    if len(df) < n0:
        notes.append(f"Dropped {n0 - len(df)} rows with invalid coordinates.")
    if temperature_unit == "K":
        df["temperature_c"] = df["temperature_c"] - 273.15
        notes.append("Temperature converted from Kelvin to °C.")
    elif temperature_unit == "F":
        df["temperature_c"] = (df["temperature_c"] - 32) * 5 / 9
        notes.append("Temperature converted from °F to °C.")
    bad = ~df["temperature_c"].between(-60, 90) & df["temperature_c"].notna()
    if bad.any():
        df.loc[bad, "temperature_c"] = np.nan
        notes.append(f"{int(bad.sum())} implausible temperatures (outside -60..90 °C) set to missing.")
    if "ndvi" in df:
        bad = ~df["ndvi"].between(-1, 1) & df["ndvi"].notna()
        if bad.any():
            df.loc[bad, "ndvi"] = np.nan
            notes.append(f"{int(bad.sum())} NDVI values outside -1..1 set to missing.")
    if "built_up_fraction" in df and df["built_up_fraction"].max() > 1.5:
        if df["built_up_fraction"].max() <= 100:
            df["built_up_fraction"] = df["built_up_fraction"] / 100
            notes.append("built_up_fraction looked like percent (0–100); divided by 100.")
        else:
            df["built_up_fraction"] = np.nan
            notes.append("built_up_fraction had impossible values; set to missing.")
    if "population" in df and (df["population"] < 0).any():
        df.loc[df["population"] < 0, "population"] = np.nan
        notes.append("Negative population values set to missing.")
    for c, (lo, hi) in RANGES.items():
        if c in df:
            bad = ~df[c].between(lo, hi) & df[c].notna()
            if bad.any():
                df.loc[bad, c] = np.nan
                notes.append(f"{int(bad.sum())} {c} values outside {lo}..{hi} set to missing.")
    if "vulnerability" in df and df["vulnerability"].notna().any():
        v = df["vulnerability"]
        if v.min() < 0 or v.max() > 1:      # any scale -> 0..1 by percentile rank
            df["vulnerability"] = v.rank(pct=True)
            notes.append("vulnerability was not on a 0..1 scale; converted to percentile rank.")
    if "cell_id" not in df.columns:
        df.insert(0, "cell_id", np.arange(len(df)))
    return df.reset_index(drop=True), notes


def build_bundle(raw: pd.DataFrame, mapping: dict, label: str, temperature_unit: str = "C",
                 temperature_kind: str = "unknown", is_synthetic: bool = False) -> DataBundle:
    """Rename mapped columns to the standard schema, clean, and wrap in a DataBundle."""
    missing = [t for t in REQUIRED if t != "cell_id" and not mapping.get(t)]
    if missing:
        raise ValueError(f"Map these required columns first: {', '.join(missing)}")
    ren = {src: tgt for tgt, src in mapping.items() if src}
    df = raw.rename(columns=ren)
    keep = [c for c in ["cell_id"] + NUMERIC if c in df.columns]
    df, notes = clean(df[keep], temperature_unit)
    if df.empty:
        raise ValueError("No valid rows after cleaning.")
    return DataBundle(df, is_synthetic, label, notes, temperature_kind)


def is_synthetic_name(name: str) -> bool:
    return Path(name).name.upper().startswith("SYNTHETIC")


def list_data_files(folder: str = "data") -> list:
    """Every readable data file in `folder` and its subfolders, as paths relative to `folder`
    (e.g. 'cairo_2023_2025.csv', 'alexandria/alex.geojson'). Real files first, newest first;
    SYNTHETIC_* files last. Hidden files and Excel lock files (~$...) are skipped."""
    root = Path(folder)
    if not root.is_dir():
        return []
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in DATA_EXTS
             and not p.name.startswith((".", "~$"))]
    files.sort(key=lambda p: (is_synthetic_name(p.name), -p.stat().st_mtime, str(p).lower()))
    return [p.relative_to(root).as_posix() for p in files]


def load_city_file(path: str, temperature_kind: str = "land surface temperature (satellite)",
                   mapping: dict | None = None, temperature_unit: str = "C") -> DataBundle:
    """Load a data file. Files named SYNTHETIC_* are labelled synthetic; all others are treated as
    real (e.g. exports from the Earth Engine script). `mapping` overrides the automatic column guess."""
    p = Path(path)
    raw = read_table(p, p.name)
    synth = is_synthetic_name(p.name)
    kind = "simulated" if synth else temperature_kind
    return build_bundle(raw, mapping or suggest_mapping(raw.columns),
                        f"{'SYNTHETIC ' if synth else ''}{p.stem}", temperature_unit, kind, synth)
