"""Template-based report (no LLM needed). Phase 4 adds optional LLM polishing."""
from datetime import date


def build_report(bundle, results: dict, scenario: dict | None = None) -> str:
    L = []
    L.append("# Urban Heat Investigation Report")
    L.append(f"*Generated {date.today().isoformat()} by UHI-MAS*\n")
    banner = ("⚠️ **SIMULATED DATA** – all numbers below come from a synthetic dataset and are NOT real measurements."
              if bundle.is_synthetic else "Data source: user-provided real data.")
    L += [banner, f"\n**Dataset:** {bundle.label}  \n**Cells:** {len(bundle.df)}  \n**Temperature type:** {bundle.temperature_kind}\n"]

    t = results.get("TemperatureAgent")
    L.append("## 1. Temperature and hot spots")
    L.append(t.summary if t and t.status == "ok" else "_Unavailable._")
    for e in (t.evidence if t else []): L.append(f"- {e}")
    for w in (t.warnings if t else []): L.append(f"- _Note:_ {w}")

    L.append("\n## 2. Land cover")
    lc = results.get("LandCoverAgent")
    L.append(lc.summary if lc else "_Unavailable._")
    for e in (lc.evidence if lc else []): L.append(f"- {e}")

    dmr = results.get("DriverModelAgent")
    L.append("\n### What explains temperature (model tested on unseen areas)")
    L.append(dmr.summary if dmr else "_Unavailable._")
    for e in (dmr.evidence if dmr and dmr.status == "ok" else []): L.append(f"- {e}")

    L.append("\n## 3. Population exposure and heat risk")
    p = results.get("PopulationAgent")
    L.append(p.summary if p else "_Unavailable._")
    rk = results.get("RiskAgent")
    if rk and rk.status == "ok":
        L.append(f"\n{rk.summary}")
        for e in rk.evidence: L.append(f"- {e}")
        for w in rk.warnings: L.append(f"- _Note:_ {w}")

    L.append("\n## 4. Possible causes (hypotheses)")
    c = results.get("CauseInvestigationAgent")
    if c and c.status == "ok":
        for h in c.findings["hypotheses"]:
            L.append(f"- **{h['hypothesis']}** — strength: {h['strength']} ({h['evidence']})")
        for cv in c.findings["caveats"]: L.append(f"- _Caveat:_ {cv}")
    else:
        L.append("_Unavailable._")

    L.append("\n## 5. Recommendations")
    m = results.get("MitigationAgent")
    if m and m.status == "ok":
        for r in m.findings["recommendations"]:
            L.append(f"- **{r['action']}** — {r['rationale']} (confidence: {r['confidence']})")
        for w in m.warnings: L.append(f"- _Note:_ {w}")

    L.append("\n## 6. Validation")
    v = results.get("ValidationAgent")
    if v and v.status == "ok":
        L += [f"- ✅ {x}" for x in v.findings["passed"]]
        L += [f"- 🚩 {x}" for x in v.findings["flags"]]

    if scenario and scenario.get("ok"):
        L.append("\n## 7. Hypothetical scenario (NOT a measurement)")
        ch = scenario["changes"]
        L.append(f"- Change applied to {scenario['scope']}: NDVI {ch['ndvi']:+.2f}, built-up share {ch['built_up_fraction']:+.2f}")
        lo, hi = scenario["mean_change_range"]
        L.append(f"- Estimated mean temperature change: {scenario['mean_change']:+.2f} °C (rough range {lo:+.2f} to {hi:+.2f})")
        L.append(f"- Hot-spot cells: {scenario['hot_before']} -> {scenario['hot_after']}")
        if "pop_hot_before" in scenario:
            L.append(f"- Population in hot spots: {scenario['pop_hot_before']:.0f} -> {scenario['pop_hot_after']:.0f}")
        L += [f"- _Assumption:_ {a}" for a in scenario["assumptions"]]
    L.append("\n## 8. Agent status")
    for n, r in results.items():
        L.append(f"- {n}: {r.status} ({r.duration_s}s)")
    return "\n".join(L)
