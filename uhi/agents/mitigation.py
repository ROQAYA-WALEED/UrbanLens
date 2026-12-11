from .base import BaseAgent, AgentResult

LIBRARY = {
    "vegetation": ("Increase tree canopy and green space (parks, street trees)",
                   "Vegetation is associated with cooler cells in this dataset."),
    "builtup": ("Use cool roofs / reflective pavements and add shade in dense built-up zones",
                "Dense built-up cells are associated with higher temperatures here."),
}


class MitigationAgent(BaseAgent):
    name, role = "MitigationAgent", "Evidence-linked mitigation recommendations"
    requires = ["CauseInvestigationAgent"]

    def run(self, bundle, results):
        hyps = results["CauseInvestigationAgent"].findings["hypotheses"]
        recs = []
        for h in hyps:
            key = "vegetation" if "vegetation" in h["hypothesis"].lower() else "builtup"
            action, why = LIBRARY[key]
            recs.append({"action": action, "rationale": why, "evidence": h["evidence"],
                         "confidence": h["strength"]})
        priority = []
        risk = results.get("RiskAgent")
        pop = results.get("PopulationAgent")
        if risk and risk.status == "ok" and "exposure" in risk.findings["components"]:
            priority = risk.findings["top_cells"][:5]
            recs.append({"action": "Prioritise the highest heat-risk cells first",
                         "rationale": "They combine strong heat with many residents"
                                      + (" and high vulnerability." if "vulnerability" in risk.findings["components"] else "."),
                         "evidence": risk.summary, "confidence": "data-based"})
        elif pop and pop.status == "ok":
            priority = pop.findings["top_cells"][:5]
            recs.append({"action": "Prioritise the most populated hot-spot cells first",
                         "rationale": "Targets interventions where most people are exposed.",
                         "evidence": pop.summary, "confidence": "data-based"})
        if not recs:
            recs.append({"action": "Collect richer data (e.g. satellite NDVI, land-surface temperature, "
                                   "population grid) before choosing interventions",
                         "rationale": "Current evidence does not support specific actions.",
                         "evidence": "n/a", "confidence": "n/a"})
        return AgentResult(self.name, "ok", f"{len(recs)} recommendation(s).",
                           {"recommendations": recs, "priority_cells": priority}, [],
                           ["Cooling magnitudes are NOT estimated here; "
                            "local pilots/studies are needed to quantify benefits."])
