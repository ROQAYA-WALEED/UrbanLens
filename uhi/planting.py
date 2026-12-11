"""Tree-planting priority and per-place reports.

Planting priority (0-100) for each URBAN cell = weighted mix of three ranks within the city:
  heat      how hot the cell is (heat anomaly, or temperature)                 default weight 0.45
  people    how many people live there (benefit reaches more people)            default weight 0.30
  low green how little vegetation it has now (room for improvement, low NDVI)   default weight 0.25
Cells that are open water (NDVI < 0) or outside the urban area get no score.
Ranks are within the city, so the score says "better than other places in this city", not an
absolute suitability. It does not know about pavement width, pipes, soil or ownership: a site
visit is always needed before planting.
"""
import html
from datetime import date

import numpy as np
import pandas as pd

from . import analysis

DEFAULT_WEIGHTS = {"heat": 0.45, "people": 0.30, "low_green": 0.25}
# Tiers by position in the city ranking: best 10 %, next 20 %, next 30 %, rest.
TIERS = [(0.10, "Top priority"), (0.30, "High"), (0.60, "Medium"), (1.01, "Low")]


def _tier(top_fraction):
    if pd.isna(top_fraction):
        return "Not scored"
    return next(label for cut, label in TIERS if top_fraction <= cut)


def planting_scores(df: pd.DataFrame, weights: dict | None = None) -> pd.DataFrame:
    """Adds planting_score (0-100), planting_rank (1 = best) and planting_tier columns."""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    out = df.copy()
    ok = out["is_urban"].astype(bool) if "is_urban" in out else pd.Series(True, index=out.index)
    ok &= out["temperature_c"].notna()
    if "ndvi" in out:
        ok &= ~(out["ndvi"] < 0)                      # open water
    u = out[ok]
    parts, used = [], {}
    heat_col = "heat_anomaly_c" if "heat_anomaly_c" in u else "temperature_c"
    parts.append(w["heat"] * analysis.pct_rank(u[heat_col])); used["heat"] = w["heat"]
    if "population" in u and u["population"].notna().any() and w["people"] > 0:
        parts.append(w["people"] * analysis.pct_rank(u["population"]).fillna(0)); used["people"] = w["people"]
    if "ndvi" in u and u["ndvi"].notna().any() and w["low_green"] > 0:
        parts.append(w["low_green"] * (1 - analysis.pct_rank(u["ndvi"])).fillna(0.5)); used["low_green"] = w["low_green"]
    total = sum(used.values()) or 1.0
    score = 100 * sum(parts) / total
    out["planting_score"] = np.nan
    out.loc[u.index, "planting_score"] = score.round(1)
    out["planting_rank"] = out["planting_score"].rank(ascending=False, method="min")
    n = out["planting_score"].notna().sum()
    out["planting_tier"] = (out["planting_rank"] / max(n, 1)).map(_tier)
    out.attrs["planting_weights"] = {k: round(v / total, 2) for k, v in used.items()}
    return out


def nearest_cell(df: pd.DataFrame, lat: float, lon: float, max_km: float = 2.0):
    """Index of the grid cell closest to a clicked point (None if the click is far from the grid)."""
    d = df.dropna(subset=["lat", "lon"])
    if d.empty:
        return None
    dy = (d["lat"] - lat) * 111.32
    dx = (d["lon"] - lon) * 111.32 * np.cos(np.deg2rad(lat))
    dist = np.hypot(dx, dy)
    i = dist.idxmin()
    return i if dist[i] <= max_km else None


def _pct(df, col, v):
    s = df[col].dropna()
    return float((s < v).mean() * 100) if len(s) and pd.notna(v) else None


def _ar_change(v: float) -> str:
    return f"{'انخفاض' if v < 0 else 'ارتفاع'} {abs(v):.2f} درجة"


SECTION_AR = {"Location": "الموقع", "Heat": "الحرارة", "Surface": "السطح", "People and risk": "السكان والخطر",
              "Tree planting": "زراعة الأشجار", "Recommendation": "التوصية"}
TIER_AR = {"Top priority": "أولوية قصوى", "High": "عالية", "Medium": "متوسطة", "Low": "منخفضة",
           "Not scored": "غير مقيّم"}
RISK_AR = {"Very high": "مرتفع جدًا", "High": "مرتفع", "Moderate": "متوسط", "Low": "منخفض", "Non-urban": "خارج المدينة"}


def cell_report(df: pd.DataFrame, idx, results: dict, bundle, driver_model: dict | None = None) -> dict:
    """Everything known about one place, in English and Arabic.

    Returns {'title', 'title_ar', 'rows', 'items', 'notes', 'notes_ar', 'markdown', 'html', ...}.
    items: (section, label_en, value_en, label_ar, value_ar); rows: (section, label_en, value_en).
    Use report_html / report_markdown with lang 'en', 'ar' or 'both'.
    """
    r = df.loc[idx]
    urban = df[df["is_urban"].astype(bool)] if "is_urban" in df else df
    T = results.get("TemperatureAgent")
    ref = T.findings["reference"] if T and T.status == "ok" else {}
    items, notes, notes_ar = [], [], []

    def missing(v):
        return v is None or (isinstance(v, float) and np.isnan(v))

    def add(section, en, ar, value, fmt="{:.2f}", unit="", unit_ar=None, pct_of=None):
        if missing(value):
            return
        num = fmt.format(value)
        v_en = num + (f" {unit}" if unit else "")
        # Arabic: words instead of "°C", "%" and +/- signs, so right-to-left text never scrambles numbers
        ua = unit_ar if unit_ar is not None else {"°C": "درجة مئوية", "%": "بالمئة"}.get(unit, unit)
        if fmt.startswith("{:+"):
            v_ar = f"{'أعلى' if value >= 0 else 'أقل'} بمقدار {abs(value):.1f} {ua}".strip()
        else:
            v_ar = f"{num} {ua}".strip()
        if pct_of is not None:
            p = _pct(urban, pct_of, value)
            if p is not None:
                v_en += f"  (higher than {p:.0f}% of urban cells)"
                v_ar += f"، أعلى من {p:.0f} بالمئة من خلايا المدينة"
        items.append((section, en, v_en, ar, v_ar))

    def add_text(section, en, ar, v_en, v_ar):
        if v_en is None or (isinstance(v_en, float) and np.isnan(v_en)):
            return
        items.append((section, en, str(v_en), ar, str(v_ar)))

    cid = int(r["cell_id"])
    title, title_ar = f"Place report: cell {cid}", f"تقرير المكان: الخلية {cid}"
    loc = f"{r['lat']:.5f}, {r['lon']:.5f}"
    add_text("Location", "Latitude, longitude", "خط العرض، خط الطول", loc,
             f"عرض {r['lat']:.5f} · طول {r['lon']:.5f}")
    is_urb = bool(r.get("is_urban", True))
    add_text("Location", "Area type", "نوع المنطقة",
             "Urban" if is_urb else "Non-urban (outside the built-up area)",
             "عمرانية" if is_urb else "غير عمرانية (خارج الكتلة المبنية)")

    add("Heat", "Daytime land surface temperature", "حرارة سطح الأرض نهارًا", r["temperature_c"], "{:.1f}", "°C",
        pct_of="temperature_c")
    if ref:
        add("Heat", "Difference from urban average", "الفرق عن متوسط المدينة",
            r["temperature_c"] - ref["urban_mean_c"], "{:+.1f}", "°C")
        if ref.get("kind") == "rural":
            add("Heat", "Difference from rural land around the city", "الفرق عن الريف المحيط",
                r["temperature_c"] - ref["reference_c"], "{:+.1f}", "°C")
    add("Heat", "Night land surface temperature", "حرارة سطح الأرض ليلًا", r.get("lst_night_c"), "{:.1f}", "°C",
        pct_of="lst_night_c")
    hs = bool(r.get("is_hotspot"))
    add_text("Heat", "Hot-spot cluster (Gi*)", "ضمن بؤرة ساخنة (Gi*)", "Yes" if hs else "No", "نعم" if hs else "لا")
    add("Heat", "Gi* z-score", "قيمة Gi* z", r.get("gi_z"), "{:.2f}")

    add("Surface", "Vegetation (NDVI)", "الغطاء النباتي (NDVI)", r.get("ndvi"), "{:.2f}", pct_of="ndvi")
    bu = r.get("built_up_fraction")
    add("Surface", "Built-up share", "نسبة المباني", bu * 100 if not missing(bu) else None, "{:.0f}", "%")
    add("Surface", "Surface reflectivity (albedo)", "انعكاسية السطح (albedo)", r.get("albedo"), "{:.2f}")
    add("Surface", "Average building height", "متوسط ارتفاع المباني", r.get("building_height_m"), "{:.1f}", "m", "م")
    add("Surface", "Distance to water", "المسافة إلى أقرب مياه", r.get("water_distance_m"), "{:,.0f}", "m", "م")
    add("Surface", "Elevation", "الارتفاع عن سطح البحر", r.get("elevation_m"), "{:.0f}", "m", "م")

    add("People and risk", "Residents (estimate)", "عدد السكان (تقديري)", r.get("population"), "{:,.0f}",
        pct_of="population")
    add("People and risk", "Heat-risk score", "درجة خطر الحرارة", r.get("risk_score"), "{:.0f}", "/ 100", "من 100")
    rc = r.get("risk_class")
    if isinstance(rc, str):
        add_text("People and risk", "Heat-risk class", "فئة الخطر", rc, RISK_AR.get(rc, rc))

    n_scored = int(df["planting_score"].notna().sum()) if "planting_score" in df else 0
    add("Tree planting", "Planting priority", "أولوية الزراعة", r.get("planting_score"), "{:.0f}", "/ 100", "من 100")
    if not missing(r.get("planting_rank")):
        add_text("Tree planting", "Rank in the city", "الترتيب في المدينة",
                 f"{int(r['planting_rank'])} of {n_scored}", f"{int(r['planting_rank'])} من {n_scored}")
    tier = r.get("planting_tier")
    if isinstance(tier, str):
        add_text("Tree planting", "Priority tier", "مستوى الأولوية", tier, TIER_AR.get(tier, tier))

    # model estimate: what if vegetation here rose by +0.1 NDVI?
    if driver_model and driver_model.get("ok") and "ndvi" in driver_model["predictors"] and not missing(r.get("ndvi")):
        P = driver_model["predictors"]
        old = df.loc[[idx], P].astype(float)
        new = old.copy()
        new["ndvi"] = min(1.0, float(r["ndvi"]) + 0.1)
        Xo, Xn = old.to_numpy(), new.to_numpy()
        lin = driver_model["full_models"]["linear"]
        gbm = driver_model["full_models"]["gbm"]
        est_lin = float(lin.predict(Xn)[0] - lin.predict(Xo)[0])
        est_gbm = float(gbm.predict(Xn)[0] - gbm.predict(Xo)[0])
        spread = [float(f.predict(Xn)[0] - f.predict(Xo)[0]) for f in driver_model["fold_models"]]
        cv = driver_model["cv"]
        add_text("Tree planting", "If greenery rises by +0.1 NDVI: straight-line model",
                 "لو زادت الخضرة 0.1+ NDVI: النموذج الخطي",
                 f"{est_lin:+.2f} °C surface temperature (R² {cv['linear']['r2']:.2f} on unseen areas)",
                 f"{_ar_change(est_lin)} في حرارة السطح، ودقة النموذج على مناطق جديدة R² = {cv['linear']['r2']:.2f}")
        add_text("Tree planting", "If greenery rises by +0.1 NDVI: gradient boosting",
                 "لو زادت الخضرة 0.1+ NDVI: نموذج Gradient Boosting",
                 f"{est_gbm:+.2f} °C (range {min(spread):+.2f} to {max(spread):+.2f} across test models; "
                 f"R² {cv['gbm']['r2']:.2f})",
                 f"{_ar_change(est_gbm)} في حرارة السطح، ويتراوح بين {_ar_change(min(spread))} و"
                 f"{_ar_change(max(spread))} حسب نماذج الاختبار، ودقة النموذج R² = {cv['gbm']['r2']:.2f}")
        notes.append("Cooling estimates are rough, hypothetical associations from this city's data, not measured "
                     "effects. Trust them more when the R² on unseen areas is higher.")
        notes_ar.append("تقديرات التبريد تقريبية ومبنية على علاقات إحصائية في بيانات هذه المدينة، وليست تأثيرًا "
                        "مقاسًا. كلما زادت قيمة R² على المناطق الجديدة زادت الثقة فيها.")

    # plain-language recommendation
    if not is_urb:
        rec = "Outside the built-up area: not a priority for urban cooling."
        rec_ar = "خارج الكتلة المبنية: ليست أولوية لتبريد المدينة."
    elif tier in ("Top priority", "High"):
        rec = ("Strong candidate for street trees, shaded walkways or pocket parks. "
               "Check pavement width, underground utilities and irrigation on site first.")
        rec_ar = ("مرشح قوي لأشجار الشوارع أو الممرات المظللة أو الحدائق الصغيرة. "
                  "يجب التأكد أولًا في الموقع من عرض الرصيف والمرافق تحت الأرض ووسيلة الري.")
        if not missing(bu) and bu > 0.9:
            rec += " Very dense area: prefer street trees, green roofs or shade structures."
            rec_ar += " منطقة شديدة الكثافة: يُفضَّل أشجار الشوارع أو الأسطح الخضراء أو مظلات التظليل."
    elif tier == "Medium":
        rec = "Moderate candidate: consider trees along main streets and cool or reflective roofs."
        rec_ar = "مرشح متوسط: يمكن زراعة أشجار على الشوارع الرئيسية واستخدام أسطح باردة أو عاكسة."
    else:
        rec = "Lower priority for new trees compared with other places in this city."
        rec_ar = "أولوية أقل لزراعة أشجار جديدة مقارنةً بأماكن أخرى في هذه المدينة."
    items.append(("Recommendation", "Suggested action", rec, "الإجراء المقترح", rec_ar))
    notes += ["Temperatures are satellite land SURFACE temperatures, not the air temperature people feel.",
              "Scores are relative to this city. A site visit is needed before any planting decision."]
    notes_ar += ["درجات الحرارة هي حرارة سطح الأرض من الأقمار الصناعية، وليست حرارة الهواء التي يشعر بها الناس.",
                 "الدرجات نسبية داخل هذه المدينة، ويلزم زيارة ميدانية قبل أي قرار زراعة."]
    if bundle.is_synthetic:
        notes.insert(0, "SIMULATED DATA: values are artificial, not real measurements.")
        notes_ar.insert(0, "بيانات محاكاة: القيم مصطنعة وليست قياسات حقيقية.")

    rep = {"title": title, "title_ar": title_ar, "label": bundle.label, "lat": float(r["lat"]),
           "lon": float(r["lon"]), "cell_id": cid, "items": items,
           "rows": [(sec, en, ven) for sec, en, ven, _, _ in items], "notes": notes, "notes_ar": notes_ar}
    rep["markdown"] = report_markdown(rep, "both")
    rep["html"] = report_html(rep, "both")
    return rep


def report_table(rep: dict, lang: str = "both") -> pd.DataFrame:
    """Rows for showing the report on screen in the chosen language."""
    if lang == "ar":
        return pd.DataFrame([(SECTION_AR.get(s, s), lar, var) for s, _, _, lar, var in rep["items"]],
                            columns=["القسم", "البند", "القيمة"])
    if lang == "en":
        return pd.DataFrame([(s, l, v) for s, l, v, _, _ in rep["items"]], columns=["Section", "Item", "Value"])
    return pd.DataFrame([(s, l, v, lar) for s, l, v, lar, _ in rep["items"]],
                        columns=["Section", "Item", "Value / القيمة", "البند"])


def report_markdown(rep: dict, lang: str = "both") -> str:
    today = date.today().isoformat()
    maps = f"https://www.google.com/maps?q={rep['lat']:.6f},{rep['lon']:.6f}"
    md = []
    if lang in ("en", "both"):
        md += [f"# {rep['title']}", f"*{rep['label']} · generated {today} by UrbanLens*"]
    if lang in ("ar", "both"):
        md += [f"# {rep['title_ar']}", f"*{rep['label']} · تاريخ الإنشاء {today} · UrbanLens*"]
    section = None
    for sec, en, ven, ar, var in rep["items"]:
        if sec != section:
            head = {"en": sec, "ar": SECTION_AR.get(sec, sec), "both": f"{sec} / {SECTION_AR.get(sec, sec)}"}[lang]
            hdr = {"en": "| Item | Value |\n| --- | --- |", "ar": "| البند | القيمة |\n| --- | --- |",
                   "both": "| Item | Value | البند | القيمة |\n| --- | --- | --- | --- |"}[lang]
            md += ["", f"## {head}", "", hdr]
            section = sec
        md.append({"en": f"| {en} | {ven} |", "ar": f"| {ar} | {var} |", "both": f"| {en} | {ven} | {ar} | {var} |"}[lang])
    if lang in ("en", "both"):
        md += ["", "## Notes", ""] + [f"- {n}" for n in rep["notes"]]
    if lang in ("ar", "both"):
        md += ["", "## ملاحظات", ""] + [f"- {n}" for n in rep["notes_ar"]]
    md.append(f"\n[Google Maps]({maps})")
    return "\n".join(md)


def report_html(rep: dict, lang: str = "both") -> str:
    e = html.escape
    today = date.today().isoformat()
    maps = f"https://www.google.com/maps?q={rep['lat']:.6f},{rep['lon']:.6f}"
    rtl = lang == "ar"
    body, section = [], None
    for sec, en, ven, ar, var in rep["items"]:
        if sec != section:
            if section is not None:
                body.append("</table>")
            if lang == "both":
                body.append(f'<h2><span>{e(sec)}</span><span dir="rtl">{e(SECTION_AR.get(sec, sec))}</span></h2><table>')
            else:
                body.append(f"<h2>{e(sec if lang == 'en' else SECTION_AR.get(sec, sec))}</h2><table>")
            section = sec
        if lang == "both":
            body.append(f'<tr><th>{e(en)}</th><td>{e(ven)}</td><td dir="rtl" class="ar">{e(var)}</td>'
                        f'<th dir="rtl" class="ar">{e(ar)}</th></tr>')
        elif lang == "ar":
            body.append(f"<tr><th>{e(ar)}</th><td>{e(var)}</td></tr>")
        else:
            body.append(f"<tr><th>{e(en)}</th><td>{e(ven)}</td></tr>")
    body.append("</table>")
    titles = []
    if lang in ("en", "both"):
        titles.append(f"<h1>{e(rep['title'])}</h1><p class='sub'>{e(rep['label'])} · generated {today} by UrbanLens</p>")
    if lang in ("ar", "both"):
        titles.append(f"<h1 dir='rtl'>{e(rep['title_ar'])}</h1><p class='sub' dir='rtl'>{e(rep['label'])} · "
                      f"تاريخ الإنشاء {today} · UrbanLens</p>")
    notes = ""
    if lang in ("en", "both"):
        notes += "<h2>Notes</h2><ul>" + "".join(f"<li>{e(n)}</li>" for n in rep["notes"]) + "</ul>"
    if lang in ("ar", "both"):
        notes += "<h2 dir='rtl'>ملاحظات</h2><ul dir='rtl'>" + "".join(f"<li>{e(n)}</li>" for n in rep["notes_ar"]) + "</ul>"
    link = {"en": "Open this place in Google Maps", "ar": "افتح المكان على خرائط جوجل",
            "both": "Open in Google Maps / افتح على خرائط جوجل"}[lang]
    tip = {"en": "Tip: use your browser's Print, then \"Save as PDF\", to get a PDF.",
           "ar": "للحصول على PDF: اختر طباعة من المتصفح ثم \"حفظ بتنسيق PDF\".",
           "both": "PDF: Print → Save as PDF · للحصول على PDF: طباعة ثم حفظ بتنسيق PDF"}[lang]
    return f"""<!DOCTYPE html><html lang="{'ar' if rtl else 'en'}" dir="{'rtl' if rtl else 'ltr'}"><head>
<meta charset="utf-8"><title>{e(rep['title_ar'] if rtl else rep['title'])}</title>
<style>
body{{font-family:Segoe UI,Tahoma,Arial,sans-serif;max-width:900px;margin:32px auto;color:#1f2937;padding:0 16px}}
h1{{font-size:23px;margin:4px 0}} .sub{{color:#6b7280;margin-top:0}}
h2{{font-size:16px;margin:22px 0 6px;color:#0e7490;border-bottom:1px solid #e5e7eb;padding-bottom:4px;
    display:flex;justify-content:space-between}}
table{{border-collapse:collapse;width:100%}} th,td{{padding:6px 8px;border-bottom:1px solid #f1f5f9;vertical-align:top;
    text-align:{'right' if rtl else 'left'}}}
th{{font-weight:600;color:#374151;width:30%}} .ar{{text-align:right}} ul{{color:#4b5563}} a{{color:#0369a1}}
@media print{{body{{margin:0}}}}
</style></head><body>
{''.join(titles)}
{''.join(body)}
{notes}
<p><a href="{maps}">{e(link)}</a></p>
<p class="sub">{e(tip)}</p>
</body></html>"""
