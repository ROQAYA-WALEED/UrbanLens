"""Coordinator: plans the investigation, dispatches tasks, handles failures."""
from .base import BaseAgent, AgentResult
from .temperature import TemperatureAgent
from .landcover import LandCoverAgent
from .population import PopulationAgent
from .cause import CauseInvestigationAgent
from .mitigation import MitigationAgent
from .validation import ValidationAgent
from .risk import RiskAgent
from .drivers import DriverModelAgent
from ..messages import MessageBus


class CoordinatorAgent(BaseAgent):
    name, role = "CoordinatorAgent", "Manages the investigation and combines results"

    def __init__(self, bus: MessageBus | None = None, z_threshold: float = 1.96,
                 method: str = "gi_star", urban_min_built: float = 0.20):
        self.bus = bus or MessageBus()
        # Execution order matters: each agent only reads results of earlier ones.
        self.pipeline = [TemperatureAgent(z_threshold, method, urban_min_built), LandCoverAgent(),
                         DriverModelAgent(), PopulationAgent(), RiskAgent(),
                         CauseInvestigationAgent(), MitigationAgent()]
        self.validator = ValidationAgent()

    def investigate(self, bundle) -> dict:
        results: dict[str, AgentResult] = {}
        self.bus.send(self.name, "ALL", "task", f"Starting investigation of '{bundle.label}'")
        for agent in self.pipeline + [self.validator]:
            missing = [r for r in agent.requires
                       if r not in results or results[r].status != "ok"]
            if missing:
                res = AgentResult(agent.name, "skipped",
                                  f"Skipped: required input from {', '.join(missing)} unavailable.")
                self.bus.send(self.name, agent.name, "warning", res.summary)
            else:
                self.bus.send(self.name, agent.name, "task", f"Please run: {agent.role}")
                res = agent.safe_run(bundle, results)
            results[agent.name] = res
            kind = {"ok": "result", "skipped": "warning", "failed": "error"}[res.status]
            self.bus.send(agent.name, self.name, kind, res.summary)
            for w in res.warnings:
                self.bus.send(agent.name, self.name, "warning", w.splitlines()[-1][:200])
        self.bus.send(self.name, "ALL", "result", "Investigation complete; assembling report.")
        return results
