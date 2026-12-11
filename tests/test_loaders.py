import io
import unittest
import pandas as pd
from uhi.agents import CoordinatorAgent
from uhi.loaders import build_bundle, suggest_mapping, load_city_file, clean
from uhi.maps import folium_available, build_map


def raw():
    return pd.DataFrame({"Latitude": [30.0, 30.1, 95.0, 30.2] * 30, "Longitude": [31.0, 31.1, 31.2, 31.3] * 30,
                         "LST": [310.0, 312.0, 311.0, 450.0] * 30, "NDVI": [.1, .3, .2, .5] * 30,
                         "built_up": [80, 60, 70, 20] * 30, "pop": [100, 200, 70, -5] * 30})


class TestLoaders(unittest.TestCase):
    def test_mapping_guess(self):
        m = suggest_mapping(raw().columns)
        self.assertEqual((m["lat"], m["temperature_c"], m["population"]), ("Latitude", "LST", "pop"))

    def test_cleaning(self):
        r = raw()
        b = build_bundle(r, suggest_mapping(r.columns), "t", temperature_unit="K")
        self.assertFalse(b.is_synthetic)
        self.assertEqual(len(b.df), 90)                       # invalid-latitude rows dropped
        self.assertLessEqual(b.df["built_up_fraction"].max(), 1.0)   # percent -> fraction
        self.assertAlmostEqual(b.df["temperature_c"].min(), 310 - 273.15, places=2)
        self.assertTrue(b.df["temperature_c"].isna().any())   # 450 K ~ 177 C is implausible
        self.assertTrue(b.df["population"].isna().any())      # negative removed
        self.assertTrue(b.notes)

    def test_missing_required(self):
        with self.assertRaises(ValueError):
            build_bundle(raw(), {"lat": "Latitude", "lon": "Longitude"}, "t")

    def test_end_to_end_real_flag(self):
        r = raw(); b = build_bundle(r, suggest_mapping(r.columns), "t", "K",
                                    "land surface temperature (satellite)")
        res = CoordinatorAgent().investigate(b)
        flags = " ".join(res["ValidationAgent"].findings["flags"])
        self.assertIn("SURFACE", flags)
        self.assertNotIn("SYNTHETIC", flags)

    def test_synthetic_filename_prefix(self):
        b = load_city_file("data/SYNTHETIC_format_example.csv")
        self.assertTrue(b.is_synthetic)

    @unittest.skipUnless(folium_available(), "folium not installed")
    def test_map_builds(self):
        r = raw(); b = build_bundle(r, suggest_mapping(r.columns), "t", "K")
        self.assertIn("leaflet", build_map(b.df)._repr_html_().lower())


if __name__ == "__main__":
    unittest.main()
