"""Folium map builder. Needs `folium` (and internet for background tiles)."""
import pandas as pd


def folium_available() -> bool:
    try:
        import folium  # noqa: F401
        return True
    except ImportError:
        return False


def build_map(df: pd.DataFrame, value_col: str = "temperature_c", max_points: int = 4000,
              title: str = "Temperature", show_hotspots: bool = True):
    import folium
    from branca.colormap import LinearColormap

    d = df.dropna(subset=["lat", "lon", value_col])
    if len(d) > max_points:
        d = d.sample(max_points, random_state=0)
    m = folium.Map(location=[d["lat"].mean(), d["lon"].mean()], zoom_start=12,
                   tiles="OpenStreetMap", control_scale=True)
    lo, hi = float(d[value_col].min()), float(d[value_col].max())
    cmap = LinearColormap(["#2c7bb6", "#ffffbf", "#d7191c"], vmin=lo, vmax=hi if hi > lo else lo + 1,
                          caption=title)
    base = folium.FeatureGroup(name=title)
    for r in d.itertuples():
        tip = f"{value_col}: {getattr(r, value_col):.2f}"
        for c in ("ndvi", "built_up_fraction", "population"):
            if hasattr(r, c) and pd.notna(getattr(r, c)):
                tip += f"<br>{c}: {getattr(r, c):.2f}"
        folium.CircleMarker([r.lat, r.lon], radius=5, weight=0, fill=True, fill_opacity=.75,
                            fill_color=cmap(getattr(r, value_col)), tooltip=tip).add_to(base)
    base.add_to(m)
    if show_hotspots and "is_hotspot" in d.columns:
        hot = folium.FeatureGroup(name="Hot spots")
        for r in d[d["is_hotspot"]].itertuples():
            folium.CircleMarker([r.lat, r.lon], radius=7, color="#000", weight=1.2,
                                fill=False).add_to(hot)
        hot.add_to(m)
    cmap.add_to(m)
    folium.LayerControl().add_to(m)
    return m


LAYER_TITLES = {
    "temperature_c": "Daytime surface temperature (°C)", "heat_anomaly_c": "Heat vs reference (°C)",
    "risk_score": "Heat-risk score", "lst_night_c": "Night surface temperature (°C)",
    "ndvi": "Vegetation (NDVI)", "built_up_fraction": "Built-up share", "population": "Residents",
}


def _cells_geojson(d: pd.DataFrame, spacing_m: float, props: list) -> dict:
    import math
    feats = []
    half_lat = spacing_m / 2 / 111_320
    for r in d.itertuples(index=True):
        half_lon = half_lat / max(math.cos(math.radians(r.lat)), 1e-6)
        ring = [[r.lon - half_lon, r.lat - half_lat], [r.lon + half_lon, r.lat - half_lat],
                [r.lon + half_lon, r.lat + half_lat], [r.lon - half_lon, r.lat + half_lat],
                [r.lon - half_lon, r.lat - half_lat]]
        p = {"idx": int(r.Index)}
        for c in props:
            v = getattr(r, c, None)
            p[c] = (None if v is None or (isinstance(v, float) and v != v) else
                    (round(float(v), 3) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)))
        feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": p})
    return {"type": "FeatureCollection", "features": feats}


def build_planting_map(df: pd.DataFrame, spacing_m: float, heat_col: str = "temperature_c",
                       top_share: float = 0.10, selected=None, show_hotspots: bool = True):
    """Grid map: every cell coloured by `heat_col`; the best tree-planting cells (top `top_share`
    by planting_score) drawn on top in green, darker green = higher priority. Click handling is done
    by the caller (streamlit-folium returns the clicked point)."""
    import folium
    from branca.colormap import LinearColormap

    d = df.dropna(subset=["lat", "lon"])
    m = folium.Map(location=[d["lat"].mean(), d["lon"].mean()], zoom_start=12,
                   tiles="OpenStreetMap", control_scale=True)
    props = [c for c in ["cell_id", heat_col, "temperature_c", "ndvi", "population", "risk_score",
                         "planting_score", "planting_tier"] if c in d.columns]
    props = list(dict.fromkeys(props))

    h = d.dropna(subset=[heat_col])
    lo, hi = float(h[heat_col].quantile(0.02)), float(h[heat_col].quantile(0.98))
    heat_cmap = LinearColormap(["#ffffcc", "#fd8d3c", "#bd0026"], vmin=lo, vmax=hi if hi > lo else lo + 1,
                               caption=LAYER_TITLES.get(heat_col, heat_col))

    def heat_style(f):
        v = f["properties"].get(heat_col)
        return {"fillColor": heat_cmap(min(max(v, lo), hi)) if v is not None else "#dddddd",
                "fillOpacity": 0.55, "color": "#ffffff", "weight": 0.3}

    tip_fields = [c for c in ["cell_id", heat_col, "planting_score", "planting_tier"] if c in props]
    folium.GeoJson(_cells_geojson(h, spacing_m, props), name=LAYER_TITLES.get(heat_col, heat_col),
                   style_function=heat_style,
                   tooltip=folium.GeoJsonTooltip(fields=tip_fields, aliases=[
                       {"cell_id": "Cell", heat_col: LAYER_TITLES.get(heat_col, heat_col),
                        "planting_score": "Planting priority", "planting_tier": "Tier"}[c] for c in tip_fields]),
                   ).add_to(m)
    legends = [(LAYER_TITLES.get(heat_col, heat_col), ["#ffffcc", "#fd8d3c", "#bd0026"], lo, hi)]

    if "planting_score" in d and d["planting_score"].notna().any():
        cut = d["planting_score"].quantile(1 - top_share)
        best = d[d["planting_score"] >= cut]
        g_lo, g_hi = float(best["planting_score"].min()), float(best["planting_score"].max())
        green = LinearColormap(["#a1d99b", "#31a354", "#00441b"], vmin=g_lo, vmax=g_hi if g_hi > g_lo else g_lo + 1,
                               caption="Tree-planting priority (darker = better)")

        def green_style(f):
            return {"fillColor": green(f["properties"]["planting_score"]), "fillOpacity": 0.85,
                    "color": "#00441b", "weight": 0.8}
        folium.GeoJson(_cells_geojson(best, spacing_m, props),
                       name=f"Best places to plant trees (top {top_share:.0%})", style_function=green_style,
                       tooltip=folium.GeoJsonTooltip(fields=[c for c in ["cell_id", "planting_score", "planting_tier"]
                                                             if c in props],
                                                     aliases=["Cell", "Planting priority", "Tier"])).add_to(m)
        legends.append(("Tree-planting priority (darker = better)", ["#a1d99b", "#31a354", "#00441b"], g_lo, g_hi))

    if show_hotspots and "is_hotspot" in d and d["is_hotspot"].any():
        hot = folium.FeatureGroup(name="Hot-spot clusters", show=False)
        folium.GeoJson(_cells_geojson(d[d["is_hotspot"].astype(bool)], spacing_m, ["cell_id"]),
                       style_function=lambda f: {"fill": False, "color": "#111111", "weight": 1.5}).add_to(hot)
        hot.add_to(m)

    if selected is not None and selected in d.index:
        r = d.loc[selected]
        folium.GeoJson(_cells_geojson(d.loc[[selected]], spacing_m, ["cell_id"]), name="Selected place",
                       style_function=lambda f: {"fill": False, "color": "#2563eb", "weight": 4}).add_to(m)
        folium.Marker([r["lat"], r["lon"]], tooltip=f"Selected: cell {int(r['cell_id'])}",
                      icon=folium.Icon(color="blue", icon="info-sign")).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    _add_legend(m, legends)
    return m


def _add_legend(m, legends):
    """Plain-HTML legend (no d3 download needed, so it also works offline)."""
    import folium
    rows = "".join(
        f'<div style="margin:4px 0 8px"><div style="font-weight:600;margin-bottom:3px">{title}</div>'
        f'<div style="height:10px;width:190px;border-radius:3px;background:linear-gradient(90deg,{",".join(colors)})"></div>'
        f'<div style="display:flex;justify-content:space-between;width:190px;font-size:11px">'
        f'<span>{lo:.1f}</span><span>{hi:.1f}</span></div></div>'
        for title, colors, lo, hi in legends)
    html = (f'<div style="position:absolute;bottom:24px;left:12px;z-index:9999;background:rgba(255,255,255,.92);'
            f'padding:8px 10px;border-radius:8px;font:12px Arial,sans-serif;color:#111;'
            f'box-shadow:0 1px 4px rgba(0,0,0,.3)">{rows}</div>')
    m.get_root().html.add_child(folium.Element(html))


def build_value_map(df: pd.DataFrame, col: str, spacing_m: float, vmin: float, vmax: float, title: str,
                    sites: pd.DataFrame | None = None, route: pd.DataFrame | None = None,
                    colors=("#ffffcc", "#fd8d3c", "#bd0026")):
    """Grid map of one value with a FIXED colour range (so two maps can be compared), optional
    chosen sites (green circles) and inspection route (numbered stops + line)."""
    import folium
    from branca.colormap import LinearColormap

    d = df.dropna(subset=["lat", "lon", col])
    m = folium.Map(location=[d["lat"].mean(), d["lon"].mean()], zoom_start=12,
                   tiles="OpenStreetMap", control_scale=True)
    cmap = LinearColormap(list(colors), vmin=vmin, vmax=vmax if vmax > vmin else vmin + 1)
    folium.GeoJson(_cells_geojson(d, spacing_m, ["cell_id", col]), name=title,
                   style_function=lambda f: {"fillColor": cmap(min(max(f["properties"][col], vmin), vmax)),
                                             "fillOpacity": 0.6, "color": "#ffffff", "weight": 0.3},
                   tooltip=folium.GeoJsonTooltip(fields=["cell_id", col], aliases=["Cell", title])).add_to(m)
    if sites is not None and len(sites):
        g = folium.FeatureGroup(name="Chosen tree sites")
        for r in sites.itertuples():
            folium.CircleMarker([r.lat, r.lon], radius=7, color="#00441b", weight=2, fill=True,
                                fill_color="#31a354", fill_opacity=0.9,
                                tooltip=f"Tree site: cell {int(r.cell_id)}").add_to(g)
        g.add_to(m)
    if route is not None and len(route):
        pts = [[r.lat, r.lon] for r in route.itertuples()] + [[route.iloc[0].lat, route.iloc[0].lon]]
        g = folium.FeatureGroup(name="Inspection route")
        folium.PolyLine(pts, color="#1d4ed8", weight=3, opacity=0.85).add_to(g)
        for r in route.itertuples():
            folium.Marker([r.lat, r.lon], tooltip=f"Stop {r.stop}: {r.name}",
                          icon=folium.DivIcon(html=f'<div style="background:#1d4ed8;color:#fff;border-radius:10px;'
                                                   f'width:20px;height:20px;text-align:center;font:bold 11px/20px Arial">'
                                                   f'{r.stop}</div>')).add_to(g)
        g.add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    _add_legend(m, [(title, list(colors), vmin, vmax)])
    return m
