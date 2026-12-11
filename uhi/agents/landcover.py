from .base import BaseAgent, AgentResult
from .. import analysis


class LandCoverAgent(BaseAgent):
    name, role = "LandCoverAgent", "Vegetation / built-up analysis and relation to temperature"
    requires = ["TemperatureAgent"]

    def run(self, bundle, results):
        df = results["TemperatureAgent"].findings["hot_df"]
        cols = [c for c in ("ndvi", "built_up_fraction") if c in bundle.available_optional]
        if not cols:
            return AgentResult(self.name, "skipped", "No ndvi or built_up_fraction columns.")
        # Associations are measured INSIDE the urban area: mixing in desert or farmland around the
        # city mostly measures "city vs countryside", not what makes one street hotter than another.
        urb = df[df["is_urban"]] if "is_urban" in df and df["is_urban"].sum() >= 30 else df
        scope = "urban cells" if len(urb) < len(df) else "all cells"
        findings, evidence, warns = {"scope": scope}, [], []
        for c in cols:
            r = analysis.correlation(urb[c], urb["temperature_c"], groups=urb.get("block_id"))
            findings[c] = r
            if r["valid"]:
                evidence.append(f"{c} vs temperature ({scope}): r={r['pearson_r']:.2f} "
                                f"(95% CI {r['ci_low']:.2f} to {r['ci_high']:.2f}, {r['ci_method']}), n={r['n']}")
            else:
                warns.append(f"Not enough valid data to correlate {c}.")
        if len(cols) == 2:
            findings["partial_ndvi_given_built"] = analysis.partial_correlation(
                urb, "ndvi", "temperature_c", "built_up_fraction")
        classes = analysis.classify_land_cover(df)
        by_class = df.assign(land_cover=classes).groupby("land_cover")["temperature_c"].agg(["mean", "count"])
        findings["by_class"] = by_class.round(2).reset_index().to_dict("records")
        findings["classified_df"] = df.assign(land_cover=classes)
        return AgentResult(self.name, "ok",
                           f"Land-cover/temperature associations computed on {scope}.", findings, evidence, warns)
