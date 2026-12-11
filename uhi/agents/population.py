from .base import BaseAgent, AgentResult
from .. import analysis


class PopulationAgent(BaseAgent):
    name, role = "PopulationAgent", "Population exposure to hot spots"
    requires = ["TemperatureAgent"]

    def run(self, bundle, results):
        if "population" not in bundle.available_optional:
            return AgentResult(self.name, "skipped", "No population data; exposure not estimated.")
        hot = results["TemperatureAgent"].findings["hot_df"]
        ex = analysis.exposure(hot)
        top = (hot[hot.is_hotspot].dropna(subset=["population"])
               .sort_values("population", ascending=False).head(10)[["cell_id", "population", "temperature_c"]])
        ex["top_cells"] = top.to_dict("records")
        return AgentResult(
            self.name, "ok",
            f"{ex['share_in_hotspots']:.1%} of population lives in hot spots "
            f"({ex['hotspot_area_share']:.1%} of area).",
            ex,
            [f"{ex['hotspot_population']:.0f} of {ex['total_population']:.0f} people in hot-spot cells"],
            ["Exposure counts people in hot cells only; it ignores age, health, income and indoor cooling."])
