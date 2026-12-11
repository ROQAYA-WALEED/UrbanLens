"""Tests for the accuracy upgrades: urban mask, rural reference, Gi*, block bootstrap, risk, driver model."""
import unittest
import numpy as np
import pandas as pd
from uhi import analysis, spatial, model as dm
from uhi.agents import CoordinatorAgent
from uhi.agents.risk import risk_scores
from uhi.data import DataBundle, generate_synthetic
from uhi.scenarios import run_scenario


def desert_city(n=30, seed=0):
    """A city in a desert: bare land around it is HOTTER than the city, with one hot urban cluster."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(xx - n / 2, yy - n / 2)
    built = np.clip(1 - r / (n / 3), 0, 1)                    # city in the middle
    ndvi = np.where(built > 0, 0.1 + 0.2 * rng.random(built.shape), 0.05)
    temp = 46 - 3 * built - 4 * ndvi + rng.normal(0, .2, built.shape)
    temp[(abs(xx - 13) <= 1) & (abs(yy - 15) <= 1)] += 4      # urban hot cluster
    pop = (built * 20000).round()
    df = pd.DataFrame({"cell_id": np.arange(n * n), "lat": (30 + yy * 0.009).ravel(),
                       "lon": (31 + xx * 0.0104).ravel(), "temperature_c": temp.ravel(),
                       "ndvi": ndvi.ravel(), "built_up_fraction": built.ravel(), "population": pop.ravel()})
    return DataBundle(df, False, "desert test", [], "land surface temperature (satellite)")


class TestSpatial(unittest.TestCase):
    def test_spacing_about_1km(self):
        b = desert_city()
        self.assertAlmostEqual(spatial.cell_spacing_m(spatial.to_xy_m(b.df.lat, b.df.lon)), 1000, delta=60)

    def test_gi_star_finds_cluster(self):
        rng = np.random.default_rng(1)
        yy, xx = np.mgrid[0:20, 0:20]
        v = rng.normal(0, 1, (20, 20)); v[8:11, 8:11] += 5
        xy = np.column_stack([xx.ravel() * 1000.0, yy.ravel() * 1000.0])
        z = spatial.getis_ord_gi_star(v.ravel(), xy, 1500)
        self.assertEqual(int(np.argmax(z)), 9 * 20 + 9)
        self.assertGreater(z.max(), 3)
        self.assertLess(spatial.fdr_threshold(z), np.inf)

    def test_block_bootstrap_ci_is_wider(self):
        b = desert_city()
        sp, _ = spatial.add_spatial_columns(b.df)
        cell = analysis.correlation(sp.ndvi, sp.temperature_c)
        block = analysis.correlation(sp.ndvi, sp.temperature_c, groups=sp.block_id)
        self.assertIn("block", block["ci_method"])
        self.assertGreaterEqual(block["ci_high"] - block["ci_low"], cell["ci_high"] - cell["ci_low"])


class TestDesertCity(unittest.TestCase):
    def setUp(self):
        self.res = CoordinatorAgent().investigate(desert_city())

    def test_hotspots_are_urban_only(self):
        hot = self.res["TemperatureAgent"].findings["hot_df"]
        self.assertGreater(int(hot.is_hotspot.sum()), 0)
        self.assertTrue(hot.loc[hot.is_hotspot, "is_urban"].all())

    def test_negative_suhi_flagged(self):
        ref = self.res["TemperatureAgent"].findings["reference"]
        self.assertEqual(ref["kind"], "rural")
        self.assertLess(ref["suhi_c"], 0)
        self.assertTrue(any("cooler than surrounding" in f for f in self.res["ValidationAgent"].findings["flags"]))

    def test_old_method_picks_desert(self):
        old = CoordinatorAgent(z_threshold=0.5, method="zscore").investigate(desert_city())
        hot = old["TemperatureAgent"].findings["hot_df"]
        self.assertFalse(hot.loc[hot.is_hotspot, "is_urban"].all())


class TestRisk(unittest.TestCase):
    def test_empty_hot_cell_scores_low(self):
        df = pd.DataFrame({"is_urban": [True] * 4, "heat_anomaly_c": [5, 5, 0, 0],
                           "population": [0, 1000, 1000, 0], "temperature_c": [40, 40, 35, 35]})
        out, comps = risk_scores(df)
        self.assertEqual(comps, ["hazard", "exposure"])
        self.assertEqual(int(out["risk_score"].idxmax()), 1)          # hot AND populated
        self.assertLess(out.loc[0, "risk_score"], out.loc[1, "risk_score"])

    def test_non_urban_has_no_score(self):
        res = CoordinatorAgent().investigate(desert_city())
        r = res["RiskAgent"].findings["risk_df"]
        self.assertTrue(r.loc[~r.is_urban, "risk_score"].isna().all())
        self.assertTrue((r["risk_score"].dropna().between(0, 100)).all())


@unittest.skipUnless(dm.SKLEARN, "scikit-learn not installed")
class TestDriverModel(unittest.TestCase):
    def test_nonlinear_signal(self):
        rng = np.random.default_rng(0)
        n = 600
        x = rng.uniform(0, 1, n)
        df = pd.DataFrame({"ndvi": x, "built_up_fraction": rng.uniform(0, 1, n),
                           "temperature_c": 40 - 6 * (x > 0.5) + rng.normal(0, .3, n)})
        m = dm.fit_driver_model(df, groups=np.arange(n) // 20)
        self.assertTrue(m["ok"])
        self.assertEqual(m["best"], "gbm")
        self.assertEqual(m["importance"][0]["driver"], "ndvi")

    def test_gbm_scenario(self):
        b = generate_synthetic(30, 42)
        res = CoordinatorAgent().investigate(b)
        hot = res["TemperatureAgent"].findings["hot_df"]
        sc = run_scenario(hot, ndvi_change=.2, method="gbm", hot_mask=hot.is_hotspot,
                          driver_model=res["DriverModelAgent"].findings)
        self.assertEqual(sc["model_used"], "gradient boosting")
        self.assertLess(sc["mean_change"], 0)
        lo, hi = sc["mean_change_range"]
        self.assertLessEqual(lo, hi)
        self.assertLessEqual(sc["hot_after"], sc["hot_before"])


if __name__ == "__main__":
    unittest.main()
