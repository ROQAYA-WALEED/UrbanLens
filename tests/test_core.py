import unittest
import numpy as np
import pandas as pd
from uhi import analysis
from uhi.agents import CoordinatorAgent
from uhi.agents.base import BaseAgent
from uhi.data import generate_synthetic, validate_schema
from uhi.report import build_report


class TestAnalysis(unittest.TestCase):
    def test_correlation_perfect(self):
        x = pd.Series(np.arange(50.0)); y = 2 * x + 1
        r = analysis.correlation(x, y)
        self.assertAlmostEqual(r["pearson_r"], 1.0, places=6)

    def test_correlation_too_few(self):
        self.assertFalse(analysis.correlation(pd.Series([1, 2]), pd.Series([1, 2]))["valid"])

    def test_hotspots(self):
        df = pd.DataFrame({"temperature_c": [30] * 98 + [45, 46]})
        self.assertEqual(int(analysis.find_hotspots(df)["is_hotspot"].sum()), 2)


class TestData(unittest.TestCase):
    def test_synthetic_flag_and_schema(self):
        b = generate_synthetic(20, 1)
        self.assertTrue(b.is_synthetic)
        self.assertEqual(validate_schema(b.df), [])
        self.assertEqual(len(b.df), 400)

    def test_reproducible(self):
        self.assertTrue(generate_synthetic(10, 5).df.equals(generate_synthetic(10, 5).df))


class TestAgents(unittest.TestCase):
    def test_full_pipeline(self):
        res = CoordinatorAgent().investigate(generate_synthetic(30, 42))
        self.assertEqual(len(res), 8)
        for name in ("TemperatureAgent", "CauseInvestigationAgent", "ValidationAgent"):
            self.assertEqual(res[name].status, "ok")
        self.assertTrue(any("SYNTHETIC" in f for f in res["ValidationAgent"].findings["flags"]))
        self.assertIn("SIMULATED DATA", build_report(generate_synthetic(30, 42), res))

    def test_missing_optional_columns_skips(self):
        b = generate_synthetic(20, 1)
        b.df = b.df[["cell_id", "lat", "lon", "temperature_c"]]
        res = CoordinatorAgent().investigate(b)
        self.assertEqual(res["LandCoverAgent"].status, "skipped")
        self.assertEqual(res["PopulationAgent"].status, "skipped")
        self.assertEqual(res["CauseInvestigationAgent"].status, "skipped")
        self.assertEqual(res["MitigationAgent"].status, "skipped")

    def test_agent_failure_is_isolated(self):
        class Bad(BaseAgent):
            name = "Bad"
            def run(self, bundle, results): raise ValueError("boom")
        r = Bad().safe_run(generate_synthetic(10, 1), {})
        self.assertEqual(r.status, "failed")

    def test_no_causal_overclaim(self):
        res = CoordinatorAgent().investigate(generate_synthetic(30, 42))
        for h in res["CauseInvestigationAgent"].findings["hypotheses"]:
            self.assertIn("may", h["hypothesis"])


if __name__ == "__main__":
    unittest.main()
