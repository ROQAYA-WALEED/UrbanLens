"""Pure-Python checks of the Earth Engine export script (no Earth Engine account needed)."""
import importlib.util
import pathlib
import sys
import types
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_script():
    if "ee" not in sys.modules:
        try:
            import ee  # noqa: F401
        except ImportError:                       # stub: season_ranges/utm_epsg never call ee
            sys.modules["ee"] = types.ModuleType("ee")
    spec = importlib.util.spec_from_file_location("export_city_data", ROOT / "gee" / "export_city_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestExportScript(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_script()

    def test_north_summer_per_year(self):
        self.assertEqual(self.m.season_ranges([2023, 2024, 2025], (6, 8)),
                         [("2023-06-01", "2023-09-01"), ("2024-06-01", "2024-09-01"), ("2025-06-01", "2025-09-01")])

    def test_south_summer_wraps_year(self):
        self.assertEqual(self.m.season_ranges([2024, 2025], (12, 2)),
                         [("2023-12-01", "2024-03-01"), ("2024-12-01", "2025-03-01")])

    def test_december_end(self):
        self.assertEqual(self.m.season_ranges([2024], (11, 12)), [("2024-11-01", "2025-01-01")])

    def test_bad_month(self):
        with self.assertRaises(ValueError):
            self.m.season_ranges([2024], (0, 2))

    def test_hemisphere_and_utm(self):
        self.assertEqual(self.m.summer_months(30.05), (6, 8))
        self.assertEqual(self.m.summer_months(-33.9), (12, 2))
        self.assertEqual(self.m.utm_epsg(31.3, 30.05), "EPSG:32636")      # Cairo
        self.assertEqual(self.m.utm_epsg(151.2, -33.9), "EPSG:32756")     # Sydney

    def test_columns_unchanged(self):
        self.assertEqual(self.m.COLUMNS, ["lat", "lon", "temperature_c", "ndvi", "albedo", "lst_night_c",
                                          "built_up_fraction", "building_height_m", "water_distance_m",
                                          "elevation_m", "population"])


if __name__ == "__main__":
    unittest.main()
