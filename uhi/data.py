"""Dataset handling: schema, synthetic generator, validation.

Every dataset is wrapped in a DataBundle that records whether it is
synthetic. This flag travels with the data into agents, UI and report.
"""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

REQUIRED = ["cell_id", "lat", "lon", "temperature_c"]
OPTIONAL = ["ndvi", "built_up_fraction", "population",
            # extra drivers / risk inputs (all optional; produced by gee/export_city_data.py)
            "albedo", "building_height_m", "water_distance_m", "elevation_m",
            "lst_night_c", "vulnerability"]
# Columns that can be used as predictors of temperature in the driver model.
PREDICTORS = ["ndvi", "built_up_fraction", "albedo", "building_height_m", "water_distance_m", "elevation_m"]


@dataclass
class DataBundle:
    df: pd.DataFrame
    is_synthetic: bool
    label: str
    notes: list = field(default_factory=list)
    temperature_kind: str = "unknown"   # e.g. 'simulated', 'land surface temperature (satellite)', 'air temperature'

    @property
    def available_optional(self) -> list:
        return [c for c in OPTIONAL if c in self.df.columns and self.df[c].notna().any()]


def validate_schema(df: pd.DataFrame) -> list:
    """Return a list of problems (empty list = OK)."""
    problems = [f"Missing required column: {c}" for c in REQUIRED if c not in df.columns]
    if not problems and df["temperature_c"].notna().sum() == 0:
        problems.append("temperature_c has no valid values")
    return problems


def generate_synthetic(grid: int = 30, seed: int = 42) -> DataBundle:
    """Simulated city grid. ALL values are artificial, not measurements.

    Relationships are built in on purpose (more built-up -> warmer,
    more vegetation -> cooler) so the agents have something to find.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:grid, 0:grid]
    # smooth "urban core" plus two secondary centres
    def blob(cx, cy, s):
        return np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (s * grid) ** 2)))
    urban = blob(.5 * grid, .5 * grid, .22) + .6 * blob(.2 * grid, .75 * grid, .12) \
        + .5 * blob(.8 * grid, .25 * grid, .10)
    built = np.clip(urban / urban.max() * .9 + rng.normal(0, .06, urban.shape), 0, 1)
    ndvi = np.clip(.75 - .8 * built + rng.normal(0, .08, built.shape), -0.05, .9)
    temp = 30 + 6.0 * built - 4.0 * ndvi + rng.normal(0, .6, built.shape)
    pop = np.clip(rng.poisson(40 + 900 * built ** 1.5), 0, None)

    df = pd.DataFrame({
        "cell_id": np.arange(grid * grid),
        "lat": (30.00 + yy * 0.002).ravel(),     # fictional location
        "lon": (31.00 + xx * 0.002).ravel(),
        "temperature_c": temp.ravel().round(2),
        "ndvi": ndvi.ravel().round(3),
        "built_up_fraction": built.ravel().round(3),
        "population": pop.ravel(),
    })
    return DataBundle(df, True, f"SYNTHETIC city grid {grid}x{grid} (seed={seed})",
                      ["All values are simulated. Not real measurements."],
                      temperature_kind="simulated")
