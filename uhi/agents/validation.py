import re
from .base import BaseAgent, AgentResult

CAUSAL = re.compile(r"\b(proves?|proven|definitely|causes?d?|is caused by|due to)\b", re.I)


class ValidationAgent(BaseAgent):
    name, role = "ValidationAgent", "Checks findings and flags unsupported conclusions"
    requires = []

    def run(self, bundle, results):
        flags, passed = [], []
        n = len(bundle.df)
        (passed if n >= 100 else flags).append(
            f"Sample size n={n}" + ("" if n >= 100 else " is small; results unstable."))
        miss = bundle.df["temperature_c"].isna().mean()
        (passed if miss < .1 else flags).append(f"Missing temperature: {miss:.1%}")
        if bundle.is_synthetic:
            flags.append("Data is SYNTHETIC: findings illustrate the method, not real-world facts.")
        for note in bundle.notes:
            if not bundle.is_synthetic:
                flags.append(f"Data note: {note}")
        if not bundle.is_synthetic and "surface" in bundle.temperature_kind.lower():
            flags.append("Temperature is land SURFACE temperature (satellite), not the air temperature people feel.")
        if not bundle.is_synthetic and bundle.temperature_kind == "unknown":
            flags.append("Temperature type not specified (surface vs air); interpret with care.")
        for name, res in results.items():
            if res.status == "failed":
                flags.append(f"{name} failed: conclusions depending on it are unavailable.")
            if res.status != "ok":
                continue
            if CAUSAL.search(res.summary):
                flags.append(f"{name}: summary uses causal wording; rephrase as association.")
        t = results.get("TemperatureAgent")
        if t and t.status == "ok":
            ref = t.findings.get("reference", {})
            if ref.get("kind") == "rural" and ref.get("suhi_c") is not None and ref["suhi_c"] < 0:
                flags.append(f"City is {abs(ref['suhi_c']):.1f} °C cooler than surrounding rural land by day; "
                             "'hot spots' are relative to the city, not to the region.")
            if ref.get("kind") != "rural":
                flags.append("No rural reference area: heat anomaly is relative to the urban median.")
        dm = results.get("DriverModelAgent")
        if dm and dm.status == "ok":
            best = dm.findings["cv"][dm.findings["best"]]
            (passed if best["r2"] >= 0.3 else flags).append(
                f"Driver model R² on unseen areas = {best['r2']:.2f}"
                + ("" if best["r2"] >= 0.3 else " (weak: scenarios are unreliable)"))
        cause = results.get("CauseInvestigationAgent")
        if cause and cause.status == "ok":
            for h in cause.findings["hypotheses"]:
                if not h.get("evidence"):
                    flags.append(f"Hypothesis without numeric evidence: {h['hypothesis']}")
            passed.append("All hypotheses carry numeric evidence" if not any(
                "without numeric" in f for f in flags) else "")
            if any(h["strength"] == "strong" for h in cause.findings["hypotheses"]):
                flags.append("Strong correlation is still not proof of causation (confounding possible).")
        return AgentResult(self.name, "ok",
                           f"{len(flags)} flag(s), {len([p for p in passed if p])} check(s) passed.",
                           {"flags": flags, "passed": [p for p in passed if p]})
