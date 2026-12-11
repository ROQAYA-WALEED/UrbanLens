import unittest
import numpy as np
import pandas as pd
from uhi.scenarios import run_scenario, fit_model
from uhi.llm import polish_report, unsupported_numbers
from uhi.data import generate_synthetic
from uhi.agents import CoordinatorAgent
from uhi.report import build_report


def exact_df(n=400):
    rng = np.random.default_rng(1)
    b = rng.uniform(0.15, 0.85, n); v = rng.uniform(0.1, 0.8, n)   # independent predictors
    return pd.DataFrame({"temperature_c": 30 + 5 * b - 3 * v, "built_up_fraction": b, "ndvi": v,
                         "population": rng.integers(10, 100, n)})


class TestScenarios(unittest.TestCase):
    def test_recovers_coefficients(self):
        m = fit_model(exact_df(), ["ndvi", "built_up_fraction"])
        self.assertAlmostEqual(m["coefs"]["built_up_fraction"], 5, places=4)
        self.assertAlmostEqual(m["coefs"]["ndvi"], -3, places=4)

    def test_no_change_is_zero(self):
        r = run_scenario(exact_df())
        self.assertAlmostEqual(r["mean_change"], 0, places=9)
        self.assertEqual(r["hot_before"], r["hot_after"])

    def test_known_effect(self):
        r = run_scenario(exact_df(), built_change=-0.1, scope="all")
        self.assertAlmostEqual(r["mean_change"], -0.5, places=3)
        self.assertLessEqual(r["hot_after"], r["hot_before"])
        self.assertLessEqual(r["pop_hot_after"], r["pop_hot_before"])

    def test_clipping_and_missing_columns(self):
        r = run_scenario(exact_df(), ndvi_change=5.0, scope="all")   # absurd change is clipped to ndvi<=1
        self.assertLess(r["mean_change"], 0)
        r2 = run_scenario(exact_df().drop(columns=["ndvi", "built_up_fraction"]), ndvi_change=.1)
        self.assertFalse(r2["ok"])

    def test_states_assumptions_and_report(self):
        b = generate_synthetic(30, 3)
        sc = run_scenario(b.df, ndvi_change=.1)
        self.assertTrue(any("HYPOTHETICAL" in a for a in sc["assumptions"]))
        rep = build_report(b, CoordinatorAgent().investigate(b), sc)
        self.assertIn("NOT a measurement", rep)


class TestLLM(unittest.TestCase):
    def test_number_guard(self):
        self.assertEqual(unsupported_numbers("mean 30.06 and 84 cells", "mean 30.06, 84 cells, and 91.5%"), ["91.5"])

    def test_success_and_hallucination_flag(self):
        fake = lambda payload, key, timeout: {"choices": [{"message": {"content": "Mean 30.06 and 999 cells"}}]}
        out = polish_report("mean 30.06", "secret", post=fake)
        self.assertTrue(out["ok"]); self.assertEqual(out["unsupported_numbers"], ["999"])

    def test_failure_never_leaks_key(self):
        def boom(payload, key, timeout): raise RuntimeError("401 bad key secret123")
        out = polish_report("x", "secret123", post=boom)
        self.assertFalse(out["ok"]); self.assertNotIn("secret123", out["error"])

    def test_no_key(self):
        self.assertFalse(polish_report("x", "")["ok"])


if __name__ == "__main__":
    unittest.main()
