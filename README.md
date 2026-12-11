# UrbanLens (UHI-MAS): Urban Heat Investigation Multi-Agent System

UrbanLens studies urban heat on a grid of city cells (normally 1 km). A team of cooperating agents finds
hot-spot clusters, links heat to land cover and people, estimates the heat-risk, ranks places for tree
planting, picks the best sites for a budget (PSO), plans a visiting route (ACO), and writes reports in
English and Arabic. It runs on real satellite data exported from Google Earth Engine or on any table you
put in the `data/` folder. No API key is needed.

---

## 1. Quick start

```bash
pip install -r requirements.txt
python -m streamlit run app.py        # on Windows "python -m" avoids PATH problems
python -m pytest tests                # 56 tests
```

The app opens in the browser. In the sidebar choose a data file (real files are listed first), then
use the tabs. The Cairo 2023-2025 file is `data/cairo_2023_2025.csv` after you export it (see section 8).

---

## 2. What happens when you press run

1. **Load data** (`uhi/loaders.py`): the chosen file is read, column names are matched (aliases or the
   "Column matching" box), units are converted, impossible values become missing and are counted.
2. **Coordinator** (`uhi/agents/coordinator.py`) runs the agents in order. Each agent is a class with
   `run(bundle, results) -> AgentResult`; hand-offs go through the `MessageBus`. `safe_run` turns a crash
   into `failed`, and agents that depend on it are marked `skipped` instead of crashing the app.
3. Results are cached in `st.session_state` by data hash + settings, so changing tabs is instant.
4. The dashboard tabs read the results; the exports are built on demand.

```
Coordinator ─▶ Temperature ─▶ LandCover ─▶ DriverModel ─▶ Population ─▶ Risk
            ─▶ CauseInvestigation ─▶ Mitigation ─▶ Validation (checks everything)
Planning (PSO + ACO) runs from the "Plan & route" tab on demand.
```

---

## 3. Project layout

The package folder **must be named `uhi`** (imports are `from uhi...`). Keep this layout, also on GitHub:

```
app.py                     Streamlit dashboard (entry point)
requirements.txt           Python packages
packages.txt               system packages for Streamlit Community Cloud (Arabic PDF font)
data/                      your data files (CSV, TSV/TXT, Excel, GeoJSON); subfolders allowed
gee/export_city_data.py    Google Earth Engine export script
uhi/
  data.py                  column lists + synthetic demo generator
  loaders.py               reads every data format, column matching, unit checks
  analysis.py              statistics (correlation, land-cover classes, ranks)
  spatial.py               urban mask, rural reference, SUHI, Getis-Ord Gi*, block bootstrap
  model.py                 driver model (gradient boosting vs linear, spatial CV)
  planting.py              planting priority + place reports (English/Arabic)
  optimize.py              PSO site selection + ACO route
  scenarios.py             "what if" greening scenarios
  maps.py                  Folium maps (planting, value, before/after)
  report.py                Markdown city report
  pdf_report.py            PDF reports (English, Arabic or both)
  llm.py                   optional AI polishing of the report (Groq)
  messages.py              MessageBus
  agents/                  the agents (see section 5)
tests/                     56 tests
```

---

## 4. Data

### 4.1 The data folder
- Every file in `data/` **and its subfolders** is listed in the sidebar: `.csv`, `.tsv`, `.txt`, `.xlsx`,
  `.xls`, `.geojson`. Real files come first, newest first. Just drop a new file in the folder and refresh.
- Files whose name starts with `SYNTHETIC_` are simulated; they are marked "(simulated)" and the app shows
  a "SIMULATED DATA" banner. Every other file is treated as real and shows a green "REAL DATA" banner with
  the file name, number of cells and the columns found.
- If a column name is not recognised, open **Column matching** in the sidebar and pick the right column.
- You can also choose **Upload your own** (CSV or GeoJSON) or the **Synthetic demo**.
- Set the temperature type (land surface / air) and unit (°C / K / °F) when they differ from the default.

### 4.2 Columns

| Column | Needed | Meaning |
|---|---|---|
| `cell_id` | yes | cell identifier |
| `lat`, `lon` | yes | cell centre |
| `temperature_c` | yes | day land surface temperature (°C) |
| `ndvi` | optional | greenery, -1 to 1 |
| `built_up_fraction` | optional | built-up share, 0 to 1 (needed for the urban mask) |
| `population` | optional | residents in the cell |
| `albedo` | optional | surface reflectance, 0 to 1 |
| `lst_night_c` | optional | night land surface temperature (°C) |
| `building_height_m` | optional | mean building height |
| `water_distance_m` | optional | distance to water |
| `elevation_m` | optional | elevation |
| `vulnerability` | optional | 0 to 1 (e.g. share of elderly); used by the risk score |

Missing optional columns make the agents that need them skip, not crash. Impossible values (NDVI > 1,
negative population, ...) become missing and are reported by the Validation agent.

---

## 5. The agents

| Agent | File | Job |
|---|---|---|
| Coordinator | `agents/coordinator.py` | runs the others in order, handles failures |
| Temperature | `agents/temperature.py` | urban mask, rural reference, SUHI, hot spots (Gi* + FDR, or z-score) |
| LandCover | `agents/landcover.py` | city-relative land-cover classes and their temperatures |
| Population | `agents/population.py` | people living in hot cells |
| Risk | `agents/risk.py` | heat-risk score 0-100 (heat × people × vulnerability) |
| DriverModel | `agents/drivers.py` | which factors explain temperature (spatial cross-validation) |
| CauseInvestigation | `agents/cause.py` | evidence-based hypotheses with block-bootstrap confidence intervals |
| Mitigation | `agents/mitigation.py` | suggested actions linked to the evidence |
| Validation | `agents/validation.py` | data-quality, synthetic-data and causation warnings |
| Planning | `optimize.py` (Plan tab) | PSO site choice + ACO route |

The agents still run in the background; the old "Agent activity" tab was removed from the dashboard.

---

## 6. Methods (short)

- **Urban mask:** built-up share ≥ 0.20 (sidebar slider). **Rural reference:** built-up < 0.05 and
  NDVI ≥ -0.05, inside the 5 km buffer. **SUHI** = urban mean - rural mean. In desert cities it is often
  negative by day; the app says so instead of calling the desert a hot spot.
- **Hot spots:** Getis-Ord Gi* with a Benjamini-Hochberg false-discovery-rate cut-off (default). The old
  citywide z-score (default z = 1.96) can be chosen for comparison.
- **Confidence intervals:** spatial block bootstrap (5 × 5-cell blocks).
- **Driver model:** HistGradientBoosting vs LinearRegression, scored with GroupKFold spatial cross-validation;
  permutation importance shows the main drivers.
- **Planting priority:** weighted percentile ranks within urban cells: heat 0.45, residents 0.30, low
  greenery 0.25. Tiers: top 10 %, top 30 %, top 60 %.
- **PSO (site selection):** number of sites = budget / cost per site. Benefit = expected cooling for residents
  weighted by heat, with 35 % spill-over to neighbour cells and no double counting. Compared with pure PSO,
  PSO + greedy start, greedy, top planting score and random choice; on a tie the simpler method is credited.
- **ACO (route):** closed tour through the chosen sites (haversine, straight-line km), compared with the
  nearest-neighbour route.
- **Scenarios:** "what if NDVI rises by X in hot spots?" using the linear or the gradient-boosting model.
  A hypothetical estimate, not a forecast.

---

## 7. Dashboard tabs

| Tab | What you get |
|---|---|
| 🌳 Planting map | heat grid with the best planting places in green (darker = higher priority); click any place for its report (PDF / HTML / Markdown); download all places as CSV |
| 🧭 Plan & route | budget, cost per site, currency, NDVI gain → PSO sites, ACO route, before/after maps; download sites CSV, route CSV, GPX and the city PDF |
| 📊 Overview | key numbers: cells, SUHI, hot spots, people exposed, data quality |
| 🗺️ Map | any variable on the map (OpenStreetMap background) |
| 🔥 Hot spots | Gi* clusters and their temperatures |
| 🌿 Land cover | temperature by land-cover class, correlations |
| 👥 Population & risk | people in hot cells, heat-risk score |
| 🔎 Causes & solutions | driver model, hypotheses with confidence intervals, suggested actions |
| 🧪 Scenarios | greening what-if with stated assumptions |
| 📄 Report | full Markdown report; optional AI-polished version (Groq key) |

**Sidebar:** data source and file, column matching, temperature type/unit, hot-spot method, z threshold,
urban built-up threshold, **Report language**, optional Groq API key.

---

## 8. Reports and languages

- Sidebar **Report language**: *English + Arabic*, *English* or *Arabic*. It controls the place report
  (PDF, HTML, Markdown) and the city PDF.
- PDFs are made with fpdf2 + uharfbuzz (Arabic letters joined and right-to-left). Numbers in Arabic text are
  written with words for % and °C so they do not get scrambled.
- Font: the app looks for an installed font that really contains Arabic letters (Arial / Tahoma / Segoe UI on
  Windows, DejaVu Sans or Noto Naskh on Linux). Set `URBANLENS_FONT` to a .ttf path to use another font.

---

## 9. Getting real data with Google Earth Engine

The script uses your project `urbanlens-517309` (or the `EE_PROJECT` environment variable).

```bash
pip install earthengine-api
earthengine authenticate                 # once
python gee/export_city_data.py Cairo --years 2023 2024 2025 --cell 1000 --buffer-km 5
# another city:
python gee/export_city_data.py --name Alexandria --bbox 29.80 31.10 30.10 31.33
```

Options: `--years`, `--months FROM TO`, `--cell` (metres), `--buffer-km`, `--folder` (Google Drive folder,
default `uhi_mas`), `--bucket` (Cloud Storage instead of Drive).
The export appears in Google Drive (Earth Engine "Tasks"). Download the CSV, e.g. `cairo_2023_2025.csv`,
and put it in `data/`. Keep the old CSV until the new one works.

Sources and fixes: MODIS LST (day + night median, per-year summer filter, scale 0.02 K → °C), Sentinel-2 NDVI,
built-up (reduceResolution to the cell), WorldPop density × cell area, albedo, building height, water distance,
elevation. Each band is averaged separately, so a missing value in one band does not remove the others.

Satellite temperature is **land surface temperature**, not air temperature.

---

## 10. Deploying on Streamlit Community Cloud

1. Push the project to GitHub with the layout of section 3 (the package folder named `uhi`, `app.py` at the top).
2. Commit the CSV files in `data/`; the cloud app can only see files that are in the repository.
   (Very large files: GitHub refuses files over 100 MB.)
3. On share.streamlit.io: **New app** → choose the repo and branch → main file `app.py` → Advanced settings →
   Python 3.12 (or 3.13).
4. `packages.txt` (already included) installs `fonts-dejavu-core`, so the Arabic PDF has a font on Linux.
5. Optional AI report: in **Settings → Secrets** add `GROQ_API_KEY = "..."`. Top-level secrets are also
   available as environment variables, which the app reads. Never commit the key to GitHub.
6. Earth Engine is not run on the cloud app; export on your computer and commit the CSV.
7. If the build is slow or fails on `geopandas`, remove it from `requirements.txt`; the app works without it
   (only GeoJSON upload needs it).

---

## 11. Tests

```bash
python -m pytest tests
```

56 tests: core agents and failure handling (`test_core`), loaders and units (`test_loaders`), scenarios and
LLM guard (`test_phase4`), spatial methods, risk and driver model (`test_accuracy`), Earth Engine script with a
stubbed `ee` module (`test_export_script`), planting and place reports (`test_planting`), PSO / ACO / PDFs
(`test_planning`), data-folder listing and column matching (`test_data_files`).

---

## 12. Limitations (say these in a presentation)

- Correlation is not causation; the driver model shows association.
- Satellite temperature is surface, not air temperature.
- Cell population is an estimate (WorldPop).
- Scenario and planting benefits assume simple, causal effects of greenery.
- Route distances are straight lines, not streets.
- Results depend on the city, season, years and cell size.

---

## 13. Change log

- **Baseline:** friend's multi-agent prototype (synthetic demo + city CSV).
- **Accuracy (steps 1-5):** urban mask, rural reference, SUHI, Gi* + FDR, block bootstrap, risk score,
  driver model with spatial CV, new optional columns, generalised export script.
- **Export script fixes:** per-year season filter, night LST median, verified bands/scales, per-band
  averaging, project `urbanlens-517309`.
- **Planting map:** green priority layer, click-a-place report, CSV download.
- **Plan & route:** PSO budget sites, ACO route, before/after maps, bilingual city PDF, real data by default.
- **Latest:** every file in `data/` (all formats, subfolders) selectable with column matching; Agent activity
  tab removed; Report language choice; Arabic place report and PDF fixed; `packages.txt` for Streamlit Cloud.
