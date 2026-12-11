"""City-level PDF report in English and Arabic (fpdf2 + HarfBuzz text shaping for Arabic).

Needs: pip install fpdf2 uharfbuzz matplotlib
Arabic needs a font that contains Arabic letters. Looked up in this order:
  URBANLENS_FONT env var (path to a .ttf) -> Windows Arial / Tahoma / Segoe UI ->
  macOS Arial Unicode -> Linux DejaVu Sans / Noto Naskh Arabic.
"""
import io
import os
from datetime import date

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")          # no screen needed (runs inside the web server)
except ImportError:  # pragma: no cover
    pass

FONT_CANDIDATES = [
    (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\arialbd.ttf"),
    (r"C:\Windows\Fonts\tahoma.ttf", r"C:\Windows\Fonts\tahomabd.ttf"),
    (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\segoeuib.ttf"),
    ("/Library/Fonts/Arial Unicode.ttf", None),
    ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", None),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf", "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Bold.ttf"),
]


def has_arabic(path: str) -> bool:
    """True if the font file contains Arabic letters (alef, beh, meem)."""
    try:
        from fontTools.ttLib import TTFont
        cmap = TTFont(path, fontNumber=0, lazy=True).getBestCmap() or {}
        return all(c in cmap for c in (0x0627, 0x0628, 0x0645))
    except Exception:
        return False


def find_font():
    """(regular, bold) paths of the first installed font that really contains Arabic letters."""
    env = os.environ.get("URBANLENS_FONT")
    if env and os.path.exists(env) and has_arabic(env):
        return env, None
    for reg, bold in FONT_CANDIDATES:
        if os.path.exists(reg) and has_arabic(reg):
            return reg, (bold if bold and os.path.exists(bold) and has_arabic(bold) else None)
    return None, None


def check_shaping():
    """Arabic letters must be joined and written right-to-left; fpdf2 needs uharfbuzz for that."""
    try:
        import uharfbuzz  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Arabic text needs the uharfbuzz package:  pip install uharfbuzz") from exc


def _fig_png(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return buf


def map_figure(df, col, vmin, vmax, title, sites=None, route=None, ax=None):
    import matplotlib.pyplot as plt
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
    d = df.dropna(subset=[col])
    sc = ax.scatter(d["lon"], d["lat"], c=d[col], cmap="YlOrRd", vmin=vmin, vmax=vmax, s=22, marker="s",
                    linewidths=0)
    if "is_urban" in df:
        nu = df[~df["is_urban"].astype(bool)]
        ax.scatter(nu["lon"], nu["lat"], s=22, marker="s", facecolors="none", edgecolors="#bbbbbb", linewidths=0.3)
    if route is not None and len(route):
        xs = list(route["lon"]) + [route.iloc[0]["lon"]]
        ys = list(route["lat"]) + [route.iloc[0]["lat"]]
        ax.plot(xs, ys, color="#1d4ed8", lw=1.4, zorder=3)
        for r in route.itertuples():
            ax.annotate(str(r.stop), (r.lon, r.lat), fontsize=6, color="white", ha="center", va="center", zorder=5,
                        bbox=dict(boxstyle="circle,pad=0.15", fc="#1d4ed8", ec="none"))
    if sites is not None and len(sites):
        ax.scatter(sites["lon"], sites["lat"], s=40, c="#31a354", edgecolors="#00441b", linewidths=1, zorder=4)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Longitude", fontsize=8)
    ax.set_ylabel("Latitude", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_aspect(1 / np.cos(np.radians(df["lat"].mean())))
    if own:
        fig.colorbar(sc, ax=ax, shrink=0.8, label="°C")
        return _fig_png(fig)
    return sc


def before_after_figure(df, after_col, vmin, vmax, sites):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    map_figure(df, "temperature_c", vmin, vmax, "Before / قبل", ax=axes[0])
    sc = map_figure(df, after_col, vmin, vmax, "After planting / بعد الزراعة", sites=sites, ax=axes[1])
    fig.colorbar(sc, ax=axes, shrink=0.8, label="°C")
    return _fig_png(fig)


def methods_figure(methods: dict, used: str | None = None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 2.6))
    names = list(methods)
    best = max(methods.values()) or 1
    vals = [100 * methods[n] / best for n in names]
    ax.barh(names[::-1], vals[::-1], color=["#0e7490" if n == used else "#9ca3af" for n in names[::-1]])
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=8)
    ax.set_xlim(0, 115)
    ax.set_xlabel("Benefit, % of the best method", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return _fig_png(fig)


class _PDF:
    """lang: 'both' (English + Arabic), 'en' or 'ar'."""

    def __init__(self, font, bold, lang="both"):
        self.lang = lang
        from fpdf import FPDF
        self.p = FPDF(format="A4")
        self.p.set_auto_page_break(True, margin=15)
        self.p.add_font("U", "", font)
        self.p.add_font("U", "B", bold or font)
        self.p.set_text_shaping(True)
        self.p.add_page()
        self.w = self.p.w - self.p.l_margin - self.p.r_margin

    def h1(self, en, ar):
        p = self.p
        p.set_font("U", "B", 17); p.set_text_color(14, 116, 144)
        if self.lang != "ar":
            p.multi_cell(self.w, 8, en, new_x="LMARGIN", new_y="NEXT")
        if self.lang != "en":
            p.multi_cell(self.w, 8, ar, align="R", new_x="LMARGIN", new_y="NEXT")
        p.set_text_color(31, 41, 55)

    def h2(self, en, ar):
        p = self.p
        p.ln(3)
        p.set_font("U", "B", 12.5); p.set_text_color(14, 116, 144)
        y = p.get_y()
        if self.lang == "both":
            p.cell(self.w / 2, 7, en)
            p.set_xy(p.l_margin + self.w / 2, y)
            p.cell(self.w / 2, 7, ar, align="R", new_x="LMARGIN", new_y="NEXT")
        elif self.lang == "en":
            p.cell(self.w, 7, en, new_x="LMARGIN", new_y="NEXT")
        else:
            p.cell(self.w, 7, ar, align="R", new_x="LMARGIN", new_y="NEXT")
        p.set_draw_color(229, 231, 235); p.line(p.l_margin, p.get_y(), p.l_margin + self.w, p.get_y())
        p.ln(1.5); p.set_text_color(31, 41, 55)

    def para(self, en, ar, size=9.5):
        p = self.p
        p.set_font("U", "", size)
        if self.lang != "ar":
            p.multi_cell(self.w, 5, en, new_x="LMARGIN", new_y="NEXT")
        if self.lang != "en":
            p.multi_cell(self.w, 5, ar, align="R", new_x="LMARGIN", new_y="NEXT")
        p.ln(1)

    def kv_table(self, rows):
        """rows: [(english label, arabic label, value)] or (en, ar, value_en, value_ar)"""
        p = self.p
        p.set_font("U", "", 9)
        rows = [r if len(r) == 4 else (r[0], r[1], r[2], r[2]) for r in rows]
        if self.lang == "both" and any(ve != va for _, _, ve, va in rows):
            p.set_font("U", "", 8.5)
            with p.table(col_widths=(27, 23, 23, 27), text_align=("LEFT", "LEFT", "RIGHT", "RIGHT"),
                         line_height=5.2, first_row_as_headings=True) as t:
                h = t.row()
                for c in ("Indicator", "Value", "القيمة", "المؤشر"):
                    h.cell(c)
                for en, ar, ve, va in rows:
                    r = t.row(); r.cell(en); r.cell(ve); r.cell(va); r.cell(ar)
        elif self.lang == "both":
            with p.table(col_widths=(42, 23, 35), text_align=("LEFT", "CENTER", "RIGHT"),
                         line_height=5.6, first_row_as_headings=True) as t:
                h = t.row()
                for c in ("Indicator", "Value / القيمة", "المؤشر"):
                    h.cell(c)
                for en, ar, v, _ in rows:
                    r = t.row(); r.cell(en); r.cell(v); r.cell(ar)
        elif self.lang == "en":
            with p.table(col_widths=(60, 40), text_align=("LEFT", "RIGHT"), line_height=5.6,
                         first_row_as_headings=True) as t:
                h = t.row(); h.cell("Indicator"); h.cell("Value")
                for en, _, v, _ in rows:
                    r = t.row(); r.cell(en); r.cell(v)
        else:
            with p.table(col_widths=(40, 60), text_align=("LEFT", "RIGHT"), line_height=5.6,
                         first_row_as_headings=True) as t:
                h = t.row(); h.cell("القيمة"); h.cell("المؤشر")
                for _, ar, _, v in rows:
                    r = t.row(); r.cell(v); r.cell(ar)
        p.ln(2)

    def table(self, header, rows, widths=None):
        p = self.p
        p.set_font("U", "", 8)
        with p.table(col_widths=widths, line_height=5, first_row_as_headings=True,
                     text_align="CENTER") as t:
            h = t.row()
            for c in header:
                h.cell(str(c))
            for row in rows:
                r = t.row()
                for c in row:
                    r.cell(str(c))
        p.ln(2)

    def image(self, buf, w=None):
        self.p.image(buf, w=w or self.w)
        self.p.ln(2)


def _font_or_raise():
    check_shaping()
    font, bold = find_font()
    if font is None:
        raise RuntimeError("No installed font contains Arabic letters. Set URBANLENS_FONT to a .ttf file "
                           "that does (for example C:\\Windows\\Fonts\\arial.ttf).")
    return font, bold


def build_city_pdf(bundle, results: dict, plan: dict | None = None, route: dict | None = None,
                   budget: dict | None = None, lang: str = "both") -> bytes:
    """Returns the PDF as bytes. lang: 'both', 'en' or 'ar'.
    Raises RuntimeError with a clear message if Arabic cannot be written."""
    font, bold = _font_or_raise() if lang != "en" else find_font()
    T = results["TemperatureAgent"]
    hot = T.findings["hot_df"]
    R = results.get("RiskAgent")
    D = results.get("DriverModelAgent")
    P = results.get("PopulationAgent")
    ref = T.findings["reference"]
    if font is None:            # English only and no TTF found: use the built-in Helvetica
        raise RuntimeError("No TrueType font found. Set URBANLENS_FONT to a .ttf file.")
    doc = _PDF(font, bold, lang)

    doc.h1("UrbanLens: urban heat and tree-planting report", "UrbanLens: تقرير الحرارة الحضرية وزراعة الأشجار")
    kind = "SIMULATED data (not real measurements)" if bundle.is_synthetic else "Real data"
    kind_ar = "بيانات محاكاة (ليست قياسات حقيقية)" if bundle.is_synthetic else "بيانات حقيقية"
    doc.para(f"{kind}: {bundle.label} · {len(bundle.df)} grid cells · generated {date.today().isoformat()}",
             f"{kind_ar}: {bundle.label} · عدد الخلايا {len(bundle.df)} · تاريخ الإنشاء {date.today().isoformat()}")

    # ---- key numbers
    doc.h2("1. Key numbers", "١. أهم الأرقام")
    rows = [("Mean urban surface temperature", "متوسط حرارة سطح المدينة", f"{ref['urban_mean_c']:.1f} °C")]
    if ref.get("suhi_c") is not None:
        rows.append(("Urban minus rural (daytime)", "الفرق بين المدينة والريف (نهارًا)", f"{ref['suhi_c']:+.1f} °C"))
    rows.append(("Hot-spot cells (Gi* clusters)", "خلايا البؤر الساخنة", str(T.findings["n_hotspots"])))
    if P is not None and P.status == "ok":
        rows.append(("Residents in hot spots", "السكان داخل البؤر الساخنة",
                     f"{P.findings['hotspot_population']:,.0f} ({P.findings['share_in_hotspots']:.1%})"))
    if R is not None and R.status == "ok":
        c = R.findings["class_counts"]
        rows.append(("Very-high / high risk cells", "خلايا خطر مرتفع جدًا / مرتفع",
                     f"{c.get('Very high', 0)} / {c.get('High', 0)}"))
    if D is not None and D.status == "ok":
        b = D.findings["best"]
        rows.append(("Model accuracy on unseen areas (R²)", "دقة النموذج على مناطق جديدة (R²)",
                     f"{D.findings['cv'][b]['r2']:.2f}"))
    doc.kv_table(rows)

    vmin, vmax = float(hot["temperature_c"].quantile(0.02)), float(hot["temperature_c"].quantile(0.98))
    doc.image(map_figure(hot, "temperature_c", vmin, vmax, "Daytime surface temperature / حرارة السطح نهارًا",
                         sites=plan["sites"] if plan else None, route=route["stops"] if route else None),
              w=doc.w * 0.78)
    doc.para("Squares are 1 km cells (grey outline = outside the city). Green dots = chosen tree sites; "
             "blue line = inspection route.",
             "كل مربع خلية مساحتها ١ كم (المربعات الرمادية خارج المدينة). النقاط الخضراء أماكن الأشجار المختارة، "
             "والخط الأزرق مسار التفتيش.", size=8.5)

    # ---- planting plan
    if plan and plan.get("ok"):
        doc.h2("2. Tree-planting plan (PSO)", "٢. خطة زراعة الأشجار (PSO)")
        btxt = ""
        btxt_ar = ""
        if budget:
            btxt = f" Budget {budget['total']:,.0f} {budget['currency']} at {budget['per_site']:,.0f} per site."
            btxt_ar = f" الميزانية {budget['total']:,.0f} {budget['currency']} بتكلفة {budget['per_site']:,.0f} لكل موقع."
        doc.para(f"{plan['k']} sites chosen, each with greenery raised by +{plan['ndvi_gain']:.2f} NDVI.{btxt} "
                 f"Cooling per site from the {plan['cooling_source']}. Chosen by: {plan['used']}.",
                 f"تم اختيار {plan['k']} موقعًا، مع زيادة الخضرة في كل موقع بمقدار {plan['ndvi_gain']:.2f}+ NDVI.{btxt_ar} "
                 f"الطريقة المستخدمة في الاختيار: {plan['used']}.")
        doc.image(methods_figure(plan["methods"], plan["used"]), w=doc.w * 0.8)
        doc.para("Benefit = expected cooling for residents, weighted by how hot their area is. "
                 "The optimiser is compared with simpler choices to check that it adds value.",
                 "الفائدة = التبريد المتوقع للسكان مع إعطاء وزن أكبر للمناطق الأشد حرارة. "
                 "تمت مقارنة طريقة التحسين بطرق أبسط للتأكد من أنها تضيف قيمة.", size=8.5)
        after = plan.get("after_df")
        if after is not None:
            doc.h2("3. Before and after", "٣. قبل وبعد")
            m = plan["after_metrics"]
            doc.kv_table([
                ("Mean urban temperature", "متوسط حرارة المدينة", f"{m['mean_before']:.2f} → {m['mean_after']:.2f} °C"),
                ("Largest local cooling", "أكبر انخفاض محلي", f"{m['max_cooling']:.2f} °C"),
                ("Cells above hot cut-off", "خلايا فوق حد الحرارة", f"{m['hot_before']} → {m['hot_after']}"),
                ("Residents in those cells", "السكان في هذه الخلايا", f"{m['pop_before']:,.0f} → {m['pop_after']:,.0f}"),
            ])
            doc.image(before_after_figure(after, "temperature_after_c", vmin, vmax, plan["sites"]))
        s = plan["sites"].copy()
        cols = [c for c in ["cell_id", "lat", "lon", "planting_score", "expected_local_cooling_c", "population"]
                if c in s.columns]
        rows = [[f"{v:,.0f}" if c == "population" else (f"{v:.4f}" if c in ("lat", "lon") else
                 (f"{v:.1f}" if isinstance(v, float) else v)) for c, v in zip(cols, r)]
                for r in s[cols].head(25).itertuples(index=False)]
        doc.h2("Chosen sites", "المواقع المختارة")
        doc.table(["Cell / الخلية", "Lat", "Lon", "Priority / الأولوية", "Cooling °C / التبريد", "Residents / السكان"][:len(cols)],
                  rows)

    # ---- route
    if route and route.get("ok"):
        doc.h2("4. Inspection route (ACO)", "٤. مسار التفتيش (ACO)")
        saved = route["nearest_neighbour_km"] - route["aco_km"]
        doc.para(f"Closed tour through {len(route['stops'])} stops: {route['aco_km']:.1f} km with ant colony "
                 f"optimisation vs {route['nearest_neighbour_km']:.1f} km with the nearest-neighbour rule "
                 f"({saved:.1f} km shorter). Straight-line distances, not roads.",
                 f"جولة مغلقة تمر على {len(route['stops'])} نقطة: {route['aco_km']:.1f} كم باستخدام خوارزمية مستعمرة النمل "
                 f"مقابل {route['nearest_neighbour_km']:.1f} كم بطريقة أقرب جار، أي أقصر بمقدار {saved:.1f} كم. "
                 "المسافات خطوط مستقيمة وليست على الطرق.")
        doc.table(["Stop / المحطة", "Place / المكان", "Lat", "Lon", "Next leg km / المسافة للتالي"],
                  [[r.stop, r.name, f"{r.lat:.4f}", f"{r.lon:.4f}", f"{r.leg_to_next_km:.2f}"]
                   for r in route["stops"].itertuples()], widths=(14, 22, 20, 20, 24))

    # ---- caveats
    doc.h2("Important notes", "ملاحظات مهمة")
    notes = [
        ("Temperatures are satellite land SURFACE temperatures, not the air temperature people feel.",
         "درجات الحرارة هي حرارة سطح الأرض من الأقمار الصناعية، وليست حرارة الهواء التي يشعر بها الناس."),
        ("Cooling estimates come from associations in this city's data; they are rough and hypothetical.",
         "تقديرات التبريد مبنية على علاقات إحصائية في بيانات هذه المدينة، وهي تقريبية وافتراضية."),
        ("Every site needs a field visit (space, pipes, soil, water, ownership) before planting.",
         "كل موقع يحتاج إلى زيارة ميدانية (المساحة، المرافق، التربة، المياه، الملكية) قبل الزراعة."),
    ]
    if bundle.is_synthetic:
        notes.insert(0, ("This report uses SIMULATED data.", "هذا التقرير يستخدم بيانات محاكاة."))
    for en, ar in notes:
        doc.para("• " + en, "• " + ar, size=9)
    return bytes(doc.p.output())


def build_place_pdf(rep: dict, lang: str = "both") -> bytes:
    """PDF of one place report (from planting.cell_report). lang: 'both', 'en' or 'ar'."""
    font, bold = _font_or_raise() if lang != "en" else find_font()
    if font is None:
        raise RuntimeError("No TrueType font found. Set URBANLENS_FONT to a .ttf file.")
    from .planting import SECTION_AR
    doc = _PDF(font, bold, lang)
    doc.h1(rep["title"], rep["title_ar"])
    doc.para(f"{rep['label']} · generated {date.today().isoformat()} by UrbanLens",
             f"{rep['label']} · تاريخ الإنشاء {date.today().isoformat()} · UrbanLens", size=8.5)
    section, rows = None, []

    def flush():
        if rows:
            doc.kv_table(rows)
    for sec, en, ven, ar, var in rep["items"]:
        if sec != section:
            flush()
            rows = []
            doc.h2(sec, SECTION_AR.get(sec, sec))
            section = sec
        rows.append((en, ar, ven, var))
    flush()
    doc.h2("Notes", "ملاحظات")
    for i in range(max(len(rep["notes"]), len(rep["notes_ar"]))):
        en = rep["notes"][i] if i < len(rep["notes"]) else ""
        ar = rep["notes_ar"][i] if i < len(rep["notes_ar"]) else ""
        doc.para("• " + en, "• " + ar, size=9)
    maps = f"https://www.google.com/maps?q={rep['lat']:.6f},{rep['lon']:.6f}"
    doc.para(f"Google Maps: {maps}", f"خرائط جوجل: {maps}", size=8.5)
    return bytes(doc.p.output())
