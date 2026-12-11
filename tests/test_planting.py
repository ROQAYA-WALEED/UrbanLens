import unittest
import numpy as np
import pandas as pd
from uhi.agents import CoordinatorAgent
from uhi.data import generate_synthetic
from uhi.planting import planting_scores, nearest_cell, cell_report


class TestPlanting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = generate_synthetic(30, 42)
        cls.res = CoordinatorAgent().investigate(cls.b)
        cls.df = planting_scores(cls.res["RiskAgent"].findings["risk_df"])

    def test_only_urban_scored_and_in_range(self):
        d = self.df
        self.assertTrue(d.loc[~d.is_urban, "planting_score"].isna().all())
        self.assertTrue(d["planting_score"].dropna().between(0, 100).all())
        self.assertEqual(int(d["planting_rank"].min()), 1)

    def test_hot_crowded_bare_beats_cool_green(self):
        df = pd.DataFrame({"is_urban": [True] * 4, "temperature_c": [40, 30, 35, 35],
                           "heat_anomaly_c": [5, -5, 0, 0], "population": [900, 10, 400, 400],
                           "ndvi": [0.05, 0.7, 0.3, 0.3]})
        out = planting_scores(df)
        self.assertEqual(int(out["planting_score"].idxmax()), 0)
        self.assertEqual(int(out["planting_score"].idxmin()), 1)

    def test_water_not_scored(self):
        df = pd.DataFrame({"is_urban": [True] * 3, "temperature_c": [30, 35, 36], "ndvi": [-0.2, 0.1, 0.2]})
        self.assertTrue(np.isnan(planting_scores(df).loc[0, "planting_score"]))

    def test_tiers_follow_rank(self):
        top = self.df[self.df["planting_tier"] == "Top priority"]
        n = self.df["planting_score"].notna().sum()
        self.assertLessEqual(len(top), int(np.ceil(0.10 * n)) + 1)

    def test_nearest_cell_and_far_click(self):
        r = self.df.iloc[123]
        self.assertEqual(nearest_cell(self.df, r.lat + 0.0001, r.lon), self.df.index[123])
        self.assertIsNone(nearest_cell(self.df, r.lat + 1, r.lon))

    def test_report_has_sections_and_downloads(self):
        idx = self.df["planting_score"].idxmax()
        rep = cell_report(self.df, idx, self.res, self.b, self.res["DriverModelAgent"].findings)
        secs = {s for s, _, _ in rep["rows"]}
        self.assertTrue({"Location", "Heat", "Tree planting", "Recommendation"} <= secs)
        self.assertIn("<!DOCTYPE html>", rep["html"])
        self.assertIn("SIMULATED", rep["markdown"])
        self.assertIn("+0.1 NDVI", rep["markdown"])


if __name__ == "__main__":
    unittest.main()
