import os
import tempfile
import time
import unittest
import pandas as pd
from uhi.loaders import list_data_files, load_city_file, read_table
from uhi.planting import cell_report, planting_scores, report_html, report_markdown, report_table


def frame(n=60):
    return pd.DataFrame({"latitude": [30 + i * 0.01 for i in range(n)], "longitude": [31.0] * n,
                         "LST": [40 + (i % 7) for i in range(n)], "NDVI": [0.2] * n})


class TestDataFolder(unittest.TestCase):
    def test_lists_all_formats_and_subfolders(self):
        with tempfile.TemporaryDirectory() as d:
            frame().to_csv(os.path.join(d, "SYNTHETIC_demo.csv"), index=False)
            os.makedirs(os.path.join(d, "alex"))
            frame().to_csv(os.path.join(d, "alex", "alex.tsv"), sep="\t", index=False)
            time.sleep(0.01)
            frame().to_csv(os.path.join(d, "Cairo.CSV"), index=False)
            open(os.path.join(d, "notes.docx"), "w").close()
            open(os.path.join(d, "~$lock.xlsx"), "w").close()
            files = list_data_files(d)
            self.assertEqual(set(files), {"SYNTHETIC_demo.csv", "alex/alex.tsv", "Cairo.CSV"})
            self.assertEqual(files[-1], "SYNTHETIC_demo.csv")              # simulated files last
            b = load_city_file(os.path.join(d, "alex", "alex.tsv"))
            self.assertFalse(b.is_synthetic)
            self.assertEqual(len(b.df), 60)

    def test_excel_and_mapping_override(self):
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            self.skipTest("openpyxl not installed")
        with tempfile.TemporaryDirectory() as d:
            df = frame().rename(columns={"LST": "surface_heat"})            # not auto-detected
            path = os.path.join(d, "city.xlsx")
            df.to_excel(path, index=False)
            self.assertIn("city.xlsx", list_data_files(d))
            with self.assertRaises(ValueError):
                load_city_file(path)
            b = load_city_file(path, mapping={"lat": "latitude", "lon": "longitude", "temperature_c": "surface_heat"})
            self.assertEqual(len(b.df), 60)


class TestBilingualReport(unittest.TestCase):
    def test_languages(self):
        from uhi.agents import CoordinatorAgent
        from uhi.data import generate_synthetic
        b = generate_synthetic(20, 2)
        res = CoordinatorAgent().investigate(b)
        df = planting_scores(res["RiskAgent"].findings["risk_df"])
        rep = cell_report(df, df["planting_score"].idxmax(), res, b, res["DriverModelAgent"].findings)
        self.assertIn("تقرير المكان", report_markdown(rep, "ar"))
        self.assertNotIn("Place report", report_markdown(rep, "ar"))
        self.assertNotIn("تقرير المكان", report_markdown(rep, "en"))
        both = report_html(rep, "both")
        self.assertIn("Place report", both); self.assertIn("تقرير المكان", both)
        self.assertIn('dir="rtl"', report_html(rep, "ar"))
        self.assertEqual(list(report_table(rep, "ar").columns), ["القسم", "البند", "القيمة"])
        try:
            import fpdf, uharfbuzz  # noqa: F401
            from uhi.pdf_report import build_place_pdf, find_font
        except ImportError:
            return
        if find_font()[0]:
            for lang in ("ar", "en", "both"):
                self.assertTrue(build_place_pdf(rep, lang).startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
