from .base import BaseAgent, AgentResult

STRONG, MODERATE = 0.5, 0.3


def _grade(r):
    """Evidence strength from correlation + bootstrap CI (association only)."""
    if not r or not r.get("valid"):
        return "insufficient"
    mag = abs(r["pearson_r"])
    ci_excludes_zero = r["ci_low"] > 0 or r["ci_high"] < 0
    if mag >= STRONG and ci_excludes_zero:
        return "strong"
    if mag >= MODERATE and ci_excludes_zero:
        return "moderate"
    return "weak"


class CauseInvestigationAgent(BaseAgent):
    name, role = "CauseInvestigationAgent", "Combines findings into possible causes (hypotheses)"
    requires = ["TemperatureAgent", "LandCoverAgent"]

    def run(self, bundle, results):
        lc = results["LandCoverAgent"].findings
        hyps = []
        ndvi, built = lc.get("ndvi"), lc.get("built_up_fraction")
        if ndvi:
            g = _grade(ndvi)
            if ndvi.get("valid") and ndvi["pearson_r"] < 0 and g in ("strong", "moderate"):
                hyps.append({"hypothesis": "Low vegetation may contribute to higher temperatures",
                             "strength": g, "evidence": f"NDVI-temperature r={ndvi['pearson_r']:.2f}"})
        if built:
            g = _grade(built)
            if built.get("valid") and built["pearson_r"] > 0 and g in ("strong", "moderate"):
                hyps.append({"hypothesis": "Dense built-up surfaces may contribute to higher temperatures",
                             "strength": g, "evidence": f"built-up-temperature r={built['pearson_r']:.2f}"})
        caveats = ["These are statistical associations. Correlation does not prove causation.",
                   "Unmeasured factors (wind, anthropogenic heat, albedo, elevation) may also matter."]
        part = lc.get("partial_ndvi_given_built")
        if part is not None and ndvi and ndvi.get("valid"):
            caveats.append(f"NDVI and built-up share overlap: controlling for built-up, the NDVI–temperature "
                           f"correlation is {part:.2f} (raw {ndvi['pearson_r']:.2f}). "
                           "The two effects cannot be cleanly separated.")
        dm = results.get("DriverModelAgent")
        if dm and dm.status == "ok":
            ranked = ", ".join(f"{r['driver']} ({r['mae_increase_c']:.2f} °C)" for r in dm.findings["importance"])
            caveats.append(f"Driver model ranking on unseen areas (error increase when shuffled): {ranked}.")
        summary = (f"{len(hyps)} possible contributing factor(s) supported by the data."
                   if hyps else "No factor is supported strongly enough by this data.")
        return AgentResult(self.name, "ok", summary,
                           {"hypotheses": hyps, "caveats": caveats},
                           [h["evidence"] for h in hyps], [])
