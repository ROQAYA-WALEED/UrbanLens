"""Base class shared by every agent."""
from dataclasses import dataclass, field
import time
import traceback


@dataclass
class AgentResult:
    agent: str
    status: str                      # "ok" | "skipped" | "failed"
    summary: str = ""
    findings: dict = field(default_factory=dict)
    evidence: list = field(default_factory=list)   # human-readable numeric facts
    warnings: list = field(default_factory=list)
    duration_s: float = 0.0


class BaseAgent:
    name = "BaseAgent"
    role = ""
    requires: list = []              # names of agents whose results are needed

    def run(self, bundle, results: dict) -> AgentResult:
        raise NotImplementedError

    def safe_run(self, bundle, results: dict) -> AgentResult:
        """Run the agent; convert any crash into a 'failed' result."""
        t0 = time.time()
        try:
            res = self.run(bundle, results)
        except Exception as exc:  # noqa: BLE001 - deliberate: isolate agent failures
            res = AgentResult(self.name, "failed", f"Agent crashed: {exc}",
                              warnings=[traceback.format_exc(limit=1)])
        res.duration_s = round(time.time() - t0, 4)
        return res
