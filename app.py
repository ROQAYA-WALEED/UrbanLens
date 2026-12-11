"""UHI-MAS dashboard. Run:  streamlit run app.py"""
import os
import pandas as pd
import plotly.express as px
import streamlit as st

from uhi.agents import CoordinatorAgent
from uhi.data import generate_synthetic
from uhi.loaders import (build_bundle, is_synthetic_name, list_data_files, load_city_file, read_table,
                         suggest_mapping)
from uhi.llm import DEFAULT_MODEL, get_api_key, polish_report, extract_numbers
from uhi.scenarios import run_scenario
from uhi.maps import build_map, folium_available
from uhi.report import build_report
from uhi.optimize import apply_plan, plan_route, plan_sites, route_gpx
from uhi.planting import (DEFAULT_WEIGHTS, cell_report, nearest_cell, planting_scores, report_html,
                          report_markdown, report_table)
from uhi.data import OPTIONAL

st.set_page_config(page_title="UHI-MAS", page_icon="🌡️", layout="wide")

# ---------- visual theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --uhi-bg: #0b1020;
  --uhi-panel: #121a2b;
  --uhi-panel-2: #172238;
  --uhi-border: rgba(148, 163, 184, .16);
  --uhi-text: #e8eef8;
  --uhi-muted: #9aa9bf;
  --uhi-cyan: #38bdf8;
  --uhi-orange: #fb923c;
}
html, body, [class*="css"] {
  font-family: 'Inter', sans-serif;
}
.stApp {
  background:
    radial-gradient(ellipse at 12% 0%, rgba(56,189,248,.10), transparent 34%),
    radial-gradient(ellipse at 92% 5%, rgba(251,146,60,.08), transparent 28%),
    var(--uhi-bg);
  color: var(--uhi-text);
}
[data-testid="stHeader"] { background: rgba(11,16,32,.75); }
[data-testid="stToolbar"] { right: 1rem; }
.block-container {
  max-width: 1500px;
  padding-top: 2rem;
  padding-bottom: 3rem;
}
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #101a2d 0%, #0d1424 100%);
  border-right: 1px solid var(--uhi-border);
}
section[data-testid="stSidebar"] .block-container {
  padding-top: 1.6rem;
}
h1, h2, h3 { color: var(--uhi-text) !important; letter-spacing: -.035em; }
p, label, .stMarkdown { color: #d7e1ef; }
small, [data-testid="stCaptionContainer"] { color: var(--uhi-muted) !important; }
.uhi-hero {
  position: relative;
  overflow: hidden;
  padding: 1.65rem 1.8rem;
  margin: .2rem 0 1.35rem 0;
  border: 1px solid rgba(56,189,248,.25);
  border-radius: 22px;
  background: linear-gradient(115deg, rgba(19,35,58,.98), rgba(20,27,45,.94) 58%, rgba(77,43,31,.45));
  box-shadow: 0 18px 50px rgba(0,0,0,.20);
}
.uhi-hero:after {
  content: "";
  position: absolute;
  width: 260px; height: 260px; right: -80px; top: -135px;
  border-radius: 50%;
  background: rgba(56,189,248,.13);
  filter: blur(3px);
}
.uhi-eyebrow {
  color: #7dd3fc; font-size: .76rem; font-weight: 800;
  letter-spacing: .16em; text-transform: uppercase;
}
.uhi-hero h1 {
  font-size: clamp(1.8rem, 3vw, 2.65rem);
  font-weight: 800; margin: .45rem 0 .35rem 0;
}
.uhi-hero p { color: #b7c7dc; margin: 0; max-width: 850px; }
.uhi-chip {
  display: inline-block; margin-top: 1rem; padding: .35rem .7rem;
  border-radius: 999px; border: 1px solid rgba(125,211,252,.25);
  background: rgba(56,189,248,.10); color: #bae6fd;
  font-size: .76rem; font-weight: 600;
}
[data-testid="stMetric"] {
  background: linear-gradient(145deg, rgba(23,34,56,.96), rgba(17,26,43,.96));
  border: 1px solid var(--uhi-border);
  border-radius: 17px;
  padding: 1rem 1.1rem;
  box-shadow: 0 8px 25px rgba(0,0,0,.12);
}
[data-testid="stMetricLabel"] { color: #a9bad0 !important; font-weight: 600; }
[data-testid="stMetricValue"] { color: #f1f7ff !important; font-weight: 800; }
[data-testid="stMetricDelta"] { font-weight: 600; }
button[data-baseweb="tab"] {
  color: #aabbd0 !important;
  font-weight: 650;
  border-radius: 10px 10px 0 0;
}
button[data-baseweb="tab"][aria-selected="true"] {
  color: #7dd3fc !important;
}
div[data-baseweb="tab-highlight"] { background: #38bdf8 !important; }
div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"],
div[data-testid="stTable"] {
  background: rgba(18,26,43,.65);
  border: 1px solid var(--uhi-border);
  border-radius: 16px;
  padding: .35rem;
}
.stButton > button, .stDownloadButton > button {
  border: 1px solid rgba(56,189,248,.35);
  border-radius: 11px;
  background: linear-gradient(110deg, #0e7490, #0369a1);
  color: white;
  font-weight: 700;
  padding: .55rem 1rem;
  transition: .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: #7dd3fc; color: white;
  transform: translateY(-1px);
  box-shadow: 0 8px 22px rgba(14,116,144,.25);
}
div[data-testid="stAlert"] { border-radius: 13px; }
div[data-testid="stExpander"] {
  border: 1px solid var(--uhi-border);
  border-radius: 14px;
  background: rgba(18,26,43,.55);
}
hr { border-color: var(--uhi-border) !important; }
[data-testid="stSelectbox"], [data-testid="stRadio"],
[data-testid="stSlider"], [data-testid="stTextInput"],
[data-testid="stFileUploader"], [data-testid="stNumberInput"] {
  border-radius: 12px;
}
.uhi-side-brand {
  padding: 1rem .9rem; margin-bottom: 1rem;
  border-radius: 16px; background: rgba(56,189,248,.08);
  border: 1px solid rgba(56,189,248,.20);
}
.uhi-side-brand strong { color: #e8f7ff; font-size: 1.05rem; }
.uhi-side-brand span { display:block; color:#8da6c1; font-size:.75rem; margin-top:.25rem; }
@media (max-width: 800px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; }
  .uhi-hero { padding: 1.25rem; }
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="uhi-hero">
  <div class="uhi-eyebrow">Urban Climate Intelligence Platform</div>
  <h1>🌡️ UHI-MAS</h1>
  <p>Urban Heat Investigation · Multi-Agent System</p>
  <span class="uhi-chip">Any city • Heat monitoring • Multi-agent analysis</span>
</div>
""", unsafe_allow_html=True)

# ---------- sidebar: data source ----------
def column_mapping_ui(raw, key: str, expanded: bool = False):
    """Column matching + unit + temperature type. Returns (mapping, unit, kind)."""
    guess, cols, mapping = suggest_mapping(raw.columns), ["(none)"] + list(raw.columns), {}
    with st.expander("Column matching and units", expanded=expanded):
        st.caption("Match your columns to the standard names (guessed automatically):")
        for target in ["lat", "lon", "temperature_c"] + OPTIONAL:
            idx = cols.index(guess[target]) if guess[target] in cols else 0
            pick = st.selectbox(target, cols, index=idx, key=f"{key}_map_{target}")
            mapping[target] = None if pick == "(none)" else pick
        unit = st.selectbox("Temperature unit", ["C", "K", "F"], key=f"{key}_unit")
        kind = st.selectbox("Temperature type", ["land surface temperature (satellite)",
                                                 "air temperature (stations)", "unknown"], key=f"{key}_kind")
    return mapping, unit, kind


def get_bundle():
    """Returns a DataBundle or None (with a message shown to the user)."""
    st.header("Data")
    # Every data file in data/ and its subfolders (CSV, TSV, Excel, GeoJSON): real files first,
    # newest first, so the app never silently shows the simulated demo when real data exists.
    files = list_data_files("data")
    options = ["City file (data/ folder)", "Synthetic demo", "Upload your own"]
    source = st.radio("Source", options, index=0 if files else 1)
    if source == "Synthetic demo":
        grid = st.slider("Grid size", 15, 50, 30)
        seed = st.number_input("Random seed", 0, 9999, 42)
        return generate_synthetic(grid, int(seed))
    if source == "City file (data/ folder)":
        if not files:
            st.error("No data files in the data/ folder yet (CSV, TSV, Excel or GeoJSON).")
            return None
        name = st.selectbox("File", files, format_func=lambda f: f + ("  (simulated)" if is_synthetic_name(f) else ""),
                            help=f"{len(files)} file(s) found in data/ and its subfolders. "
                                 "Files named SYNTHETIC_* are simulated; all others are real.")
        path = os.path.join("data", name)
        try:
            raw = read_table(path, name)
        except Exception as exc:
            st.error(f"Could not read {name}: {exc}")
            return None
        guess = suggest_mapping(raw.columns)
        missing = [t for t in ("lat", "lon", "temperature_c") if not guess[t]]
        if missing:
            st.warning(f"Could not find {', '.join(missing)} automatically. Match the columns below.")
        mapping, unit, kind = column_mapping_ui(raw, f"file_{name}", expanded=bool(missing))
        try:
            return load_city_file(path, "simulated" if is_synthetic_name(name) else kind, mapping, unit)
        except Exception as exc:
            st.error(f"Could not load {name}: {exc}")
            return None
    up = st.file_uploader("CSV, TSV, Excel or GeoJSON", type=["csv", "tsv", "txt", "xlsx", "xls", "geojson", "json"])
    if up is None:
        st.info("Upload a file to begin.")
        return None
    try:
        raw = read_table(up, up.name)
    except Exception as exc:
        st.error(f"Could not read file: {exc}")
        return None
    mapping, unit, kind = column_mapping_ui(raw, "upload", expanded=True)
    is_syn = st.checkbox("This file contains simulated data", value=False)
    try:
        return build_bundle(raw, mapping, up.name, unit, kind, is_syn)
    except ValueError as exc:
        st.error(str(exc))
        return None

with st.sidebar:
    st.markdown("""
    <div class="uhi-side-brand">
      <strong>🌡️ UHI-MAS</strong>
      <span>Urban Heat Intelligence</span>
    </div>
    """, unsafe_allow_html=True)
    bundle = get_bundle()
    st.subheader("Hot-spot method")
    method_label = st.radio("Method", ["Clusters inside the city (Gi*)", "Old: citywide z-score"],
                            help="Gi* finds groups of hot cells inside the built-up area and compares the "
                                 "city with rural land. The old method can flag hot desert around the city.")
    method = "gi_star" if method_label.startswith("Clusters") else "zscore"
    st.subheader("Report language / لغة التقرير")
    lang_label = st.radio("Exports", ["English + العربية", "English", "العربية"], label_visibility="collapsed")
    LANG = {"English + العربية": "both", "English": "en", "العربية": "ar"}[lang_label]
    z = st.slider("Hot-spot threshold (z-score)", 0.5, 3.0, 1.96 if method == "gi_star" else 1.5, 0.01)
    urban_min = st.slider("Urban cell = built-up share at least", 0.05, 0.6, 0.20, 0.05,
                          help="Cells below this are treated as non-urban and never marked as hot spots.")
    st.divider()
    st.subheader("Optional: AI-polished report")
    api_key = st.text_input("Groq API key", type="password", value=get_api_key(),
                            help="Not stored. Leave empty to use the built-in report only.")
    llm_model = st.text_input("Model", DEFAULT_MODEL)
if bundle is None:
    st.stop()

# Run the agents once per dataset + settings; clicks on the map then only redraw, not re-analyse.
_key = (int(pd.util.hash_pandas_object(bundle.df, index=True).sum()), bundle.label, z, method, urban_min)
if st.session_state.get("_run_key") != _key:
    coord = CoordinatorAgent(z_threshold=z, method=method, urban_min_built=urban_min)
    st.session_state["_results"] = coord.investigate(bundle)
    st.session_state["_log"] = coord.bus.to_records()
    st.session_state["_run_key"] = _key
    st.session_state.pop("selected_cell", None)
results = st.session_state["_results"]
log = st.session_state["_log"]
grid = max(10, int(len(bundle.df) ** 0.5))

if bundle.is_synthetic:
    st.warning("**SIMULATED DATA** – values are artificial, not real measurements.")
else:
    extra = [c for c in bundle.available_optional]
    st.success(f"REAL DATA: {bundle.label} · {len(bundle.df)} cells · temperature type: "
               f"{bundle.temperature_kind} · columns: {', '.join(['temperature_c'] + extra)}")

T = results["TemperatureAgent"]
hot = T.findings["hot_df"] if T.status == "ok" else bundle.df
R = results.get("RiskAgent")
if R is not None and R.status == "ok":
    hot = R.findings["risk_df"]

scenario_result = None
tabs = st.tabs(["🌳 Planting map", "🧭 Plan & route", "📊 Overview", "🗺️ Map", "🔥 Hot spots", "🌿 Land cover",
                "👥 Population & risk", "🔎 Causes & solutions",
                "🧪 Scenarios", "📄 Report"])

with tabs[0]:
    st.subheader("Where to plant trees")
    st.caption("Colours show heat. Green cells are the best places to plant trees (darker green = higher "
               "priority). Click anywhere on the map to open a report for that place.")
    if T.status != "ok":
        st.error(T.summary)
    else:
        with st.expander("Map settings and how priority is calculated", expanded=False):
            c1, c2 = st.columns(2)
            heat_opts = [c for c in ["temperature_c", "heat_anomaly_c", "risk_score", "lst_night_c"]
                         if c in hot.columns and hot[c].notna().any()]
            heat_layer = c1.selectbox("Background colour", heat_opts,
                                      format_func=lambda c: {"temperature_c": "Daytime surface temperature",
                                                             "heat_anomaly_c": "Heat vs reference",
                                                             "risk_score": "Heat-risk score",
                                                             "lst_night_c": "Night surface temperature"}[c])
            top_share = c2.slider("Highlight the best", 5, 30, 10, 5, format="%d%% of urban cells") / 100
            st.markdown("**Weights** (priority = weighted mix of ranks within the city)")
            w1, w2, w3 = st.columns(3)
            weights = {"heat": w1.slider("Heat", 0.0, 1.0, DEFAULT_WEIGHTS["heat"], 0.05),
                       "people": w2.slider("Residents", 0.0, 1.0, DEFAULT_WEIGHTS["people"], 0.05),
                       "low_green": w3.slider("Little greenery now", 0.0, 1.0, DEFAULT_WEIGHTS["low_green"], 0.05)}
            st.caption("Only urban cells are scored; open water and non-urban land are skipped. "
                       "Scores are relative to this city. A site visit is always needed before planting.")
        pdf = planting_scores(hot, weights)
        spacing = T.findings["spatial"]["cell_spacing_m"]
        sel = st.session_state.get("selected_cell")
        sel = sel if sel in pdf.index else None

        left, right = st.columns([3, 2])
        with left:
            try:
                from streamlit_folium import st_folium
                from uhi.maps import build_planting_map
                fmap = build_planting_map(pdf, spacing, heat_layer, top_share, selected=sel)
                out = st_folium(fmap, height=620, use_container_width=True,
                                returned_objects=["last_clicked"], key="planting_map")
                click = (out or {}).get("last_clicked")
                if click:
                    idx = nearest_cell(pdf, click["lat"], click["lng"], max_km=max(1.0, spacing / 1000 * 1.5))
                    if idx is not None and idx != sel:
                        st.session_state["selected_cell"] = idx
                        st.rerun()
            except ImportError:
                st.warning("Install the map component for clickable maps:  pip install streamlit-folium")
                ids = pdf.sort_values("planting_score", ascending=False)["cell_id"].tolist()
                pick = st.selectbox("Choose a cell", ids)
                st.session_state["selected_cell"] = pdf.index[pdf["cell_id"] == pick][0]
                sel = st.session_state["selected_cell"]
        with right:
            if sel is None:
                st.info("Click a place on the map to see its report here.")
                n_top = int((pdf["planting_tier"] == "Top priority").sum())
                st.metric("Top-priority planting cells", n_top)
            else:
                D = results.get("DriverModelAgent")
                rep = cell_report(pdf, sel, results, bundle, D.findings if D is not None and D.status == "ok" else None)
                st.markdown(f"#### {rep['title_ar'] if LANG == 'ar' else rep['title']}")
                r = pdf.loc[sel]
                m1, m2, m3 = st.columns(3)
                m1.metric("Temperature", f"{r['temperature_c']:.1f} °C")
                m2.metric("Planting priority", f"{r['planting_score']:.0f}" if pd.notna(r.get("planting_score")) else "n/a")
                m3.metric("Heat risk", f"{r['risk_score']:.0f}" if pd.notna(r.get("risk_score")) else "n/a")
                st.dataframe(report_table(rep, LANG), hide_index=True, width="stretch", height=380)
                for n in (rep["notes_ar"] if LANG == "ar" else rep["notes"]):
                    st.caption(n)
                cid = int(r["cell_id"])
                suffix = {"both": "en_ar", "en": "en", "ar": "ar"}[LANG]
                d0, d1, d2 = st.columns(3)
                try:
                    from uhi.pdf_report import build_place_pdf
                    d0.download_button("Report PDF", build_place_pdf(rep, LANG), f"urbanlens_cell_{cid}_{suffix}.pdf",
                                       "application/pdf", type="primary")
                except ImportError:
                    d0.caption("PDF: pip install fpdf2 uharfbuzz")
                except RuntimeError as exc:
                    d0.caption(str(exc))
                d1.download_button("Report HTML", report_html(rep, LANG), f"urbanlens_cell_{cid}_{suffix}.html",
                                   "text/html", help="Opens in any browser; Print → Save as PDF also works.")
                d2.download_button("Report Markdown", report_markdown(rep, LANG), f"urbanlens_cell_{cid}_{suffix}.md")

        st.markdown("##### Best places to plant trees")
        cols = [c for c in ["planting_rank", "cell_id", "lat", "lon", "planting_score", "planting_tier",
                            "temperature_c", "ndvi", "population", "risk_score"] if c in pdf.columns]
        top = pdf.dropna(subset=["planting_score"]).sort_values("planting_score", ascending=False)[cols]
        st.dataframe(top.head(20).round(3), hide_index=True, width="stretch")
        st.download_button("Download all scored places (CSV)", top.round(5).to_csv(index=False),
                           "urbanlens_planting_sites.csv", "text/csv")

with tabs[1]:
    st.subheader("Planting plan within a budget (PSO) and inspection route (ACO)")
    if T.status != "ok":
        st.error(T.summary)
    else:
        c1, c2, c3, c4 = st.columns(4)
        currency = c1.text_input("Currency", "EGP")
        budget_total = c2.number_input("Total budget", 0.0, 1e10, 1_000_000.0, 50_000.0, format="%.0f")
        per_site = c3.number_input("Cost per site", 1.0, 1e9, 50_000.0, 5_000.0, format="%.0f",
                                   help="Trees, planting, irrigation and care for one ~1 km² cell's street trees "
                                        "(your assumption; change it).")
        ndvi_gain = c4.slider("Greenery added per site (NDVI)", 0.05, 0.30, 0.10, 0.05)
        k = int(max(1, min(60, budget_total // per_site)))
        st.caption(f"Budget allows **{k} sites** (max 60). Cooling spreads 35 % to next-door cells. "
                   "Only urban cells are eligible.")
        start = st.radio("Route starts at", ["Highest-priority site", "Map centre", "Custom point"], horizontal=True)
        s_lat = s_lon = None
        if start == "Map centre":
            s_lat, s_lon = float(hot["lat"].mean()), float(hot["lon"].mean())
        elif start == "Custom point":
            cc1, cc2 = st.columns(2)
            s_lat = cc1.number_input("Start latitude", -90.0, 90.0, float(hot["lat"].mean()), format="%.5f")
            s_lon = cc2.number_input("Start longitude", -180.0, 180.0, float(hot["lon"].mean()), format="%.5f")

        D = results.get("DriverModelAgent")
        dmodel = D.findings if D is not None and D.status == "ok" else None
        plan_key = (st.session_state["_run_key"], k, ndvi_gain, start, s_lat, s_lon)
        if st.button("Run optimisation", type="primary") or st.session_state.get("_plan_key") == plan_key:
            if st.session_state.get("_plan_key") != plan_key:
                with st.spinner("Choosing sites (PSO) and planning the route (ACO)..."):
                    pdf_df = planting_scores(hot)
                    plan = plan_sites(pdf_df, dmodel, k=k, ndvi_gain=ndvi_gain)
                    if plan["ok"]:
                        after_df, metrics = apply_plan(pdf_df, plan)
                        plan["after_df"], plan["after_metrics"] = after_df, metrics
                        route = plan_route(plan["sites"], s_lat, s_lon)
                    else:
                        route = None
                st.session_state["_plan"], st.session_state["_route"] = plan, route
                st.session_state["_plan_key"] = plan_key
            plan, route = st.session_state["_plan"], st.session_state["_route"]
            if not plan["ok"]:
                st.error(plan["reason"])
            else:
                m = plan["after_metrics"]
                mc = st.columns(4)
                mc[0].metric("Sites chosen", plan["k"], help=f"Chosen by: {plan['used']}")
                mc[1].metric("Mean urban temperature", f"{m['mean_after']:.2f} °C",
                             delta=f"{m['mean_after'] - m['mean_before']:+.2f} °C", delta_color="inverse")
                mc[2].metric("Hot cells", m["hot_after"], delta=m["hot_after"] - m["hot_before"], delta_color="inverse",
                             help=f"Urban cells at or above {m['hot_cut_c']:.1f} °C, before and after.")
                mc[3].metric("People in hot cells", f"{m['pop_after']:,.0f}",
                             delta=f"{m['pop_after'] - m['pop_before']:+,.0f}", delta_color="inverse")
                st.caption(f"Cooling per site from the {plan['cooling_source']}. Estimates are hypothetical.")

                st.markdown("##### Did the optimiser help? (validation against simpler methods)")
                best = max(plan["methods"].values()) or 1
                comp = pd.DataFrame([{"method": n, "benefit_%_of_best": round(100 * v / best, 1)}
                                     for n, v in plan["methods"].items()])
                st.plotly_chart(px.bar(comp, x="benefit_%_of_best", y="method", orientation="h",
                                       color=comp["method"].eq(plan["used"]).map({True: "Used", False: "Compared"}),
                                       color_discrete_map={"Used": "#0e7490", "Compared": "#9ca3af"},
                                       labels={"benefit_%_of_best": "Benefit, % of best", "method": ""}),
                                width="stretch")
                st.caption(f"Used: **{plan['used']}**. Benefit = expected cooling for residents, weighted by heat. "
                           "On a tie the simpler method is credited.")

                st.markdown("##### Before and after (same colour scale)")
                after_df = plan["after_df"]
                vmin = float(after_df["temperature_c"].quantile(0.02))
                vmax = float(after_df["temperature_c"].quantile(0.98))
                b1, b2 = st.columns(2)
                try:
                    from streamlit_folium import st_folium
                    from uhi.maps import build_value_map
                    spacing = T.findings["spatial"]["cell_spacing_m"]
                    with b1:
                        st.caption("Before: today's daytime surface temperature")
                        st_folium(build_value_map(after_df, "temperature_c", spacing, vmin, vmax, "Before (°C)"),
                                  height=430, use_container_width=True, returned_objects=[], key="map_before")
                    with b2:
                        st.caption("After: with trees at the chosen sites")
                        st_folium(build_value_map(after_df, "temperature_after_c", spacing, vmin, vmax, "After (°C)",
                                                  sites=plan["sites"]),
                                  height=430, use_container_width=True, returned_objects=[], key="map_after")
                    st.markdown("##### Inspection route")
                    r = route
                    st.write(f"ACO route: **{r['aco_km']:.1f} km** for {len(r['stops'])} stops, versus "
                             f"{r['nearest_neighbour_km']:.1f} km with the nearest-neighbour rule "
                             f"({r['nearest_neighbour_km'] - r['aco_km']:.1f} km shorter). Straight-line distances.")
                    st_folium(build_value_map(after_df, "cooling_c", spacing, 0.0, max(0.01, m["max_cooling"]),
                                              "Expected cooling (°C)", sites=plan["sites"], route=r["stops"],
                                              colors=("#f7fcf5", "#74c476", "#00441b")),
                              height=520, use_container_width=True, returned_objects=[], key="map_route")
                except ImportError:
                    st.info("Install streamlit-folium for the maps:  pip install streamlit-folium")
                st.dataframe(route["stops"], hide_index=True, width="stretch")

                site_cols = [c for c in ["cell_id", "lat", "lon", "planting_score", "expected_local_cooling_c",
                                         "temperature_c", "population"] if c in plan["sites"].columns]
                dl = st.columns(4)
                dl[0].download_button("Sites (CSV)", plan["sites"][site_cols].round(5).to_csv(index=False),
                                      "urbanlens_tree_sites.csv", "text/csv")
                dl[1].download_button("Route (CSV)", route["stops"].to_csv(index=False), "urbanlens_route.csv", "text/csv")
                dl[2].download_button("Route (GPX for GPS apps)", route_gpx(route["stops"]), "urbanlens_route.gpx",
                                      "application/gpx+xml")
                try:
                    from uhi.pdf_report import build_city_pdf
                    pdf_key = (plan_key, budget_total, per_site, currency, LANG)
                    if st.session_state.get("_pdf_key") != pdf_key:
                        st.session_state["_pdf"] = build_city_pdf(
                            bundle, results, plan, route,
                            {"total": budget_total, "per_site": per_site, "currency": currency}, lang=LANG)
                        st.session_state["_pdf_key"] = pdf_key
                    pdf_bytes = st.session_state["_pdf"]
                    dl[3].download_button(f"City report PDF ({lang_label})", pdf_bytes,
                                          f"urbanlens_city_report_{ {'both': 'en_ar', 'en': 'en', 'ar': 'ar'}[LANG] }.pdf",
                                          "application/pdf", type="primary")
                except ImportError:
                    dl[3].info("For the PDF: pip install fpdf2 uharfbuzz matplotlib")
                except RuntimeError as exc:
                    dl[3].warning(str(exc))
        else:
            st.info("Set the budget, then press **Run optimisation**.")

with tabs[2]:
    if T.status == "ok":
        s = T.findings["stats"]
        ref = T.findings["reference"]
        c = st.columns(5)
        c[0].metric("Mean °C (all cells)", f"{s['mean']:.1f}")
        c[1].metric("Urban mean °C", f"{ref['urban_mean_c']:.1f}")
        c[2].metric("Urban minus rural °C", f"{ref['suhi_c']:+.1f}" if ref["suhi_c"] is not None else "n/a",
                    help="Surface urban heat island. Negative = city cooler than surrounding land by day.")
        c[3].metric("Urban cells", T.findings["n_urban"])
        c[4].metric("Hot-spot cells", T.findings["n_hotspots"])
        for w in T.warnings: st.info(w)
    fig = px.density_heatmap(hot, x="lon", y="lat", z="temperature_c", histfunc="avg",
                             nbinsx=grid, nbinsy=grid, color_continuous_scale="YlOrRd",
                             title="Temperature heat map" + (" (simulated)" if bundle.is_synthetic else ""))
    st.plotly_chart(fig, width="stretch")
    st.plotly_chart(px.histogram(hot, x="temperature_c", nbins=40, title="Temperature distribution"),
                    width="stretch")

with tabs[3]:
    layer = st.selectbox("Layer", [c for c in ["risk_score", "temperature_c", "heat_anomaly_c", "gi_z",
                                               "lst_night_c", "ndvi", "albedo", "built_up_fraction",
                                               "building_height_m", "water_distance_m", "population"]
                                   if c in hot.columns and hot[c].notna().any()])
    if folium_available():
        m = build_map(hot, layer, title=layer)
        try:
            from streamlit_folium import st_folium
            st_folium(m, height=560, use_container_width=True, returned_objects=[], key="layer_map")
        except ImportError:
            st.info("Install streamlit-folium to show this map:  pip install streamlit-folium")
        st.caption("Interactive map (background tiles need internet). Black rings = hot spots.")
    else:
        st.info("Install folium for the interactive map: pip install folium. Showing a plain plot instead.")
        st.plotly_chart(px.scatter(hot, x="lon", y="lat", color=layer, color_continuous_scale="YlOrRd"),
                        width="stretch")

with tabs[4]:
    st.write(T.summary)
    cat = hot["is_hotspot"].map({True: "Hot spot", False: "Urban"}).astype(object)
    if "is_urban" in hot:
        cat[~hot["is_urban"].astype(bool)] = "Non-urban (excluded)"
    fig = px.scatter(hot.assign(category=cat), x="lon", y="lat", color="category", opacity=.8,
                     color_discrete_map={"Hot spot": "#d62728", "Urban": "#9aa9bf",
                                         "Non-urban (excluded)": "#e9dcc0"}, title="Hot-spot map")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(hot[hot.is_hotspot].sort_values("temperature_c", ascending=False).head(25))

with tabs[5]:
    lc = results["LandCoverAgent"]
    st.write(lc.summary)
    if lc.status == "ok":
        for e in lc.evidence: st.write("•", e)
        d = lc.findings["classified_df"]
        for col in ("ndvi", "built_up_fraction"):
            if col in d:
                st.plotly_chart(px.scatter(d, x=col, y="temperature_c", color="land_cover",
                                           opacity=.5, trendline=None,
                                           title=f"{col} vs temperature"), width="stretch")
        st.dataframe(pd.DataFrame(lc.findings["by_class"]))
        st.caption("Association only – correlation does not prove causation.")

with tabs[6]:
    p = results["PopulationAgent"]
    st.write(p.summary)
    if p.status == "ok":
        st.metric("Share of population in hot spots", f"{p.findings['share_in_hotspots']:.1%}")
        st.dataframe(pd.DataFrame(p.findings["top_cells"]))
        for w in p.warnings: st.caption(w)
    st.subheader("Heat-risk score (0 to 100)")
    if R is not None and R.status == "ok":
        st.write(R.summary)
        st.caption("Score = 100 x geometric mean of heat, people and (if available) vulnerability, each ranked "
                   "within the city. Relative to this city, not an absolute danger level.")
        counts = R.findings["class_counts"]
        order = ["Very high", "High", "Moderate", "Low", "Non-urban"]
        st.plotly_chart(px.bar(x=[k for k in order if k in counts], y=[counts[k] for k in order if k in counts],
                               labels={"x": "Risk class", "y": "Cells"}, title="Cells per risk class"),
                        width="stretch")
        st.dataframe(pd.DataFrame(R.findings["top_cells"]), width="stretch")
        for w in R.warnings: st.caption(w)
    else:
        st.write(R.summary if R is not None else "Unavailable.")

with tabs[7]:
    cz, mi = results["CauseInvestigationAgent"], results["MitigationAgent"]
    st.subheader("Possible causes")
    if cz.status == "ok":
        for h in cz.findings["hypotheses"]:
            st.write(f"**{h['hypothesis']}** — *{h['strength']}* ({h['evidence']})")
        for cv in cz.findings["caveats"]: st.caption(cv)
    else:
        st.write(cz.summary)
    st.subheader("What explains temperature")
    D = results.get("DriverModelAgent")
    if D is not None and D.status == "ok":
        st.write(D.summary)
        cv = D.findings["cv"]
        st.dataframe(pd.DataFrame([{"model": "Gradient boosting", **cv["gbm"]},
                                   {"model": "Straight line", **cv["linear"]}]).round(3),
                     width="stretch")
        st.plotly_chart(px.bar(pd.DataFrame(D.findings["importance"]), x="mae_increase_c", y="driver",
                               orientation="h", labels={"mae_increase_c": "Error increase when shuffled (°C)",
                                                        "driver": ""},
                               title="Driver importance on unseen areas"), width="stretch")
        st.caption("Tested with spatial cross-validation: whole blocks of the city are held out.")
        for w in D.warnings: st.warning(w)
    elif D is not None:
        st.caption(D.summary)
    st.subheader("Recommendations")
    if mi.status == "ok":
        for r in mi.findings["recommendations"]:
            st.write(f"✅ **{r['action']}** — {r['rationale']} *(confidence: {r['confidence']})*")
        for w in mi.warnings: st.caption(w)
    st.subheader("Validation")
    v = results["ValidationAgent"]
    if v.status == "ok":
        for x in v.findings["passed"]: st.success(x)
        for x in v.findings["flags"]: st.warning(x)

with tabs[8]:
    st.subheader("What-if scenarios (hypothetical)")
    st.warning("Scenarios are **hypothetical estimates** from associations in this dataset, not predictions.")
    has_ndvi = "ndvi" in bundle.available_optional
    has_built = "built_up_fraction" in bundle.available_optional
    if not (has_ndvi or has_built):
        st.info("Scenarios need an ndvi or built_up_fraction column.")
    else:
        c1, c2, c3 = st.columns(3)
        dn = c1.slider("Change in NDVI", -0.3, 0.5, 0.10, 0.05) if has_ndvi else 0.0
        db = c2.slider("Change in built-up share", -0.5, 0.5, 0.0, 0.05) if has_built else 0.0
        scope = c3.radio("Apply to", ["hotspots", "all"], horizontal=True)
        D = results.get("DriverModelAgent")
        dmodel = D.findings if D is not None and D.status == "ok" else None
        use_gbm = dmodel is not None and dmodel["best"] == "gbm"
        model_pick = st.radio("Model", ["Gradient boosting", "Straight line"], index=0 if use_gbm else 1,
                              horizontal=True, disabled=dmodel is None,
                              help="The better model on unseen areas is pre-selected.")
        sc = run_scenario(hot, dn, db, scope, z, method="gbm" if model_pick == "Gradient boosting" else "linear",
                          hot_mask=hot["is_hotspot"] if "is_hotspot" in hot else None, driver_model=dmodel)
        if not sc["ok"]:
            st.error(sc["reason"])
        else:
            scenario_result = sc
            lo, hi = sc["mean_change_range"]
            m = st.columns(3)
            m[0].metric("Mean temperature change", f"{sc['mean_change']:+.2f} °C", help=f"Rough range {lo:+.2f} to {hi:+.2f} °C")
            m[1].metric("Hot-spot cells", sc["hot_after"], delta=sc["hot_after"] - sc["hot_before"], delta_color="inverse")
            if "pop_hot_after" in sc:
                m[2].metric("People in hot spots", f"{sc['pop_hot_after']:.0f}",
                            delta=f"{sc['pop_hot_after'] - sc['pop_hot_before']:+.0f}", delta_color="inverse")
            st.plotly_chart(px.bar(x=["Before", "After"], y=[sc["hot_before"], sc["hot_after"]],
                                   labels={"x": "", "y": "Hot-spot cells"}), width="stretch")
            with st.expander("Assumptions and model", expanded=True):
                for a in sc["assumptions"]: st.write("•", a)
                if sc["model_used"] == "linear":
                    st.write("Coefficients (°C per unit):", {k: round(v, 2) for k, v in sc["model"]["coefs"].items()})

with tabs[9]:
    report = build_report(bundle, results, scenario_result)
    st.markdown(report)
    st.download_button("Download report (.md)", report, "uhi_report.md")
    st.divider()
    st.subheader("AI-polished version (optional)")
    if not api_key:
        st.caption("Enter a Groq API key in the sidebar to enable. The report above is complete without it.")
    elif st.button("Generate with LLM"):
        with st.spinner("Calling LLM..."):
            out = polish_report(report, api_key, llm_model)
        if not out["ok"]:
            st.error(out["error"] + " The built-in report above is unaffected.")
        else:
            if out["unsupported_numbers"]:
                st.error(
                    "AI report rejected: it contains numbers not found in the original report: "
                    f"{', '.join(out['unsupported_numbers'])}."
                )
                st.warning(
                    "The original report above is safe to use. "
                    "The AI-generated version is hidden because its numerical accuracy could not be verified."
                )
            else:
                st.success("Number check passed: every number appears in the original report.")
                st.markdown(out["text"])
                st.download_button(
                    "Download AI version (.md)",
                    out["text"],
                    "uhi_report_ai.md"
                )