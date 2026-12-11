"""Temperature agent: urban heat island and hot-spot CLUSTERS inside the urban area.

Method (default "gi_star"):
  1. Urban mask: cells with built-up share >= urban_min_built (default 0.20).
  2. Reference: mean temperature of rural cells (built-up < 5 %, not water). The heat anomaly
     of a cell = its temperature minus that reference. Urban mean minus rural mean = SUHI.
  3. Getis-Ord Gi* on urban cells only (neighbours within 1.5 cells). A hot spot is an urban
     cell whose Gi* z-score passes the Benjamini-Hochberg false-discovery cut-off (alpha 0.05)
     and is at least z_threshold.
Method "zscore" reproduces the original behaviour (citywide z-score, every cell eligible).
"""
import numpy as np
from .base import BaseAgent, AgentResult
from .. import analysis, spatial


class TemperatureAgent(BaseAgent):
    name, role = "TemperatureAgent", "Urban heat island and hot-spot clusters"

    def __init__(self, z_threshold: float = 1.96, method: str = "gi_star",
                 urban_min_built: float = spatial.URBAN_MIN_BUILT):
        self.z = z_threshold
        self.method = method
        self.urban_min_built = urban_min_built

    def run(self, bundle, results):
        df = bundle.df
        stats = analysis.summary_stats(df["temperature_c"])
        if not stats:
            return AgentResult(self.name, "failed", "No valid temperature values.")
        sp, settings = spatial.add_spatial_columns(df, urban_min_built=self.urban_min_built)
        urban, rural = sp["is_urban"], sp["is_rural"]
        valid = sp["temperature_c"].notna()
        ref = spatial.heat_reference(sp, urban & valid, rural)
        sp["heat_anomaly_c"] = sp["temperature_c"] - ref["reference_c"]
        warnings = []

        # classic citywide z-score, kept for comparison and for the "zscore" method
        sp["z_temp"] = analysis.find_hotspots(sp, 0)["z_temp"]
        sp["gi_z"] = np.nan

        if self.method == "zscore":
            sp["is_hotspot"] = sp["z_temp"] >= self.z
            cut = self.z
            method_txt = f"citywide z-score >= {self.z}"
        else:
            idx = sp.index[urban & valid]
            if len(idx) < 10:
                return AgentResult(self.name, "failed",
                                   f"Only {len(idx)} urban cells with temperature; need at least 10.")
            xy = sp.loc[idx, ["x_m", "y_m"]].to_numpy()
            gi = spatial.getis_ord_gi_star(sp.loc[idx, "temperature_c"].to_numpy(), xy,
                                           settings["gi_radius_m"])
            sp.loc[idx, "gi_z"] = gi
            cut = max(self.z, spatial.fdr_threshold(gi))
            sp["is_hotspot"] = (sp["gi_z"] >= cut).fillna(False).astype(bool)
            method_txt = (f"Getis-Ord Gi* clusters inside the urban area, z >= {cut:.2f}, "
                          "false-discovery-rate controlled" if np.isfinite(cut) else
                          "Getis-Ord Gi*: no significant cluster")
            if not np.isfinite(cut):
                warnings.append("No cluster passes the false-discovery-rate test; no hot spots reported.")

        n_hot = int(sp["is_hotspot"].sum())
        urban_mean = ref["urban_mean_c"]
        gap = float(sp.loc[sp.is_hotspot, "temperature_c"].mean() - urban_mean) if n_hot else 0.0
        n_urban = int(urban.sum())

        evidence = [f"all cells: mean={stats['mean']:.2f} °C, std={stats['std']:.2f}, range "
                    f"{stats['min']:.2f}–{stats['max']:.2f}, n={stats['n']}",
                    f"urban cells: {n_urban} of {len(sp)} (built-up >= {self.urban_min_built:.0%}), "
                    f"urban mean {urban_mean:.2f} °C"]
        if ref["kind"] == "rural":
            evidence.append(f"rural reference: {ref['n_rural']} cells, mean {ref['reference_c']:.2f} °C; "
                            f"surface urban heat island (urban minus rural) = {ref['suhi_c']:+.2f} °C")
            if ref["suhi_c"] < 0:
                warnings.append("Urban area is COOLER than surrounding rural land by day (a 'surface urban cool "
                                "island', common in deserts where bare ground heats strongly). Hot spots are "
                                "therefore ranked inside the city only.")
        else:
            warnings.append(f"Only {ref['n_rural']} rural cells: heat anomaly is measured against the urban "
                            "median instead of rural land. Export a larger area to get a rural reference.")
        old_hot = int(((sp["z_temp"] >= 1.5) & ~urban).sum())
        if self.method != "zscore" and old_hot:
            evidence.append(f"{old_hot} non-urban cells would have been flagged by the old citywide z>=1.5 rule; "
                            "they are excluded now.")
        if not n_hot:
            warnings.append("No hot spots at this threshold.")

        return AgentResult(
            self.name, "ok",
            f"{n_hot} hot-spot cells ({method_txt}); they average {gap:.2f} °C above the urban mean.",
            findings={"stats": stats, "n_hotspots": n_hot, "hotspot_excess_c": gap,
                      "z_threshold": self.z, "z_cut": cut, "method": self.method,
                      "reference": ref, "spatial": settings, "n_urban": n_urban, "hot_df": sp},
            evidence=evidence, warnings=warnings)
