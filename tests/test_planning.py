import unittest
import numpy as np
import pandas as pd
from uhi.agents import CoordinatorAgent
from uhi.data import generate_synthetic
from uhi.planting import planting_scores
from uhi import optimize as op


class TestSitesAndRoute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = generate_synthetic(30, 42)
        cls.res = CoordinatorAgent().investigate(cls.b)
        cls.df = planting_scores(cls.res["RiskAgent"].findings["risk_df"])
        cls.plan = op.plan_sites(cls.df, cls.res["DriverModelAgent"].findings, k=15)

    def test_plan_basics(self):
        p = self.plan
        self.assertTrue(p["ok"])
        self.assertEqual(len(p["sites"]), 15)
        self.assertEqual(p["sites"].index.nunique(), 15)
        self.assertTrue(p["sites"]["is_urban"].all())

    def test_optimisers_beat_simple_baselines(self):
        m = self.plan["methods"]
        self.assertGreaterEqual(m["Greedy"], m["Top planting score"])
        self.assertGreater(m["PSO"], m["Random (average of 50)"])
        self.assertGreaterEqual(m["PSO + greedy start"], m["Greedy"] - 1e-9)   # never worse than its start

    def test_pso_history_never_decreases(self):
        h = np.array(self.plan["pso_history"])
        self.assertTrue((np.diff(h) >= -1e-9).all())

    def test_before_after(self):
        after, m = op.apply_plan(self.df, self.plan)
        self.assertTrue((after["temperature_after_c"] <= after["temperature_c"] + 1e-9).all())
        self.assertLessEqual(m["mean_after"], m["mean_before"])
        self.assertLessEqual(m["hot_after"], m["hot_before"])

    def test_aco_not_worse_than_nearest_neighbour(self):
        r = op.plan_route(self.plan["sites"])
        self.assertLessEqual(r["aco_km"], r["nearest_neighbour_km"] + 1e-9)
        self.assertEqual(len(r["stops"]), 15)
        self.assertEqual(sorted(r["stops"]["name"]), sorted("Site " + self.plan["sites"]["cell_id"].astype(int).astype(str)))
        self.assertIn("<gpx", op.route_gpx(r["stops"]))

    def test_aco_square(self):
        lat = np.array([30.0, 30.0, 30.01, 30.01]); lon = np.array([31.0, 31.01, 31.01, 31.0])
        D = op.haversine_matrix(lat, lon)
        r = op.route_aco(D, 0, iters=20)
        self.assertAlmostEqual(r["length"], op.tour_length(D, [0, 1, 2, 3]), places=3)


class TestPDF(unittest.TestCase):
    def test_pdf_builds(self):
        try:
            import fpdf, uharfbuzz, matplotlib  # noqa: F401
        except ImportError:
            self.skipTest("fpdf2 / uharfbuzz / matplotlib not installed")
        from uhi.pdf_report import build_city_pdf, find_font
        if find_font()[0] is None:
            self.skipTest("no Arabic-capable font on this machine")
        b = generate_synthetic(20, 1)
        res = CoordinatorAgent().investigate(b)
        df = planting_scores(res["RiskAgent"].findings["risk_df"])
        plan = op.plan_sites(df, res["DriverModelAgent"].findings, k=8)
        plan["after_df"], plan["after_metrics"] = op.apply_plan(df, plan)
        pdf = build_city_pdf(b, res, plan, op.plan_route(plan["sites"]),
                             {"total": 400000, "per_site": 50000, "currency": "EGP"})
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertGreater(len(pdf), 20000)


if __name__ == "__main__":
    unittest.main()
