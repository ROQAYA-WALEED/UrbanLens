"""Export a city grid (CSV) from Google Earth Engine for use in UHI-MAS / UrbanLens.

Setup (once):  pip install earthengine-api   then   earthengine authenticate
Run (PowerShell, from the project folder):
    python gee\\export_city_data.py Cairo
    python gee\\export_city_data.py Alexandria --years 2023 2024 2025
    python gee\\export_city_data.py --name Riyadh --bbox 46.55 24.55 46.90 24.85
    python gee\\export_city_data.py Cairo --bucket my-bucket        (Cloud Storage instead of Drive)
Result: a CSV in your Google Drive folder 'uhi_mas' (or the bucket). Put it in the project's data\\ folder.
Your Earth Engine project: EE_PROJECT environment variable, else the default below.

Columns (all public datasets, one row per grid cell):
  temperature_c      Landsat 8+9 C2 L2 ST_B10 daytime LAND SURFACE temperature (°C), per-pixel median of
                     all clear scenes in the selected summers
  ndvi               Landsat surface reflectance (NIR-Red)/(NIR+Red), same median composite
  albedo             Landsat shortwave albedo (Liang 2001 coefficients mapped to Landsat 8/9 bands)
  lst_night_c        MODIS Aqua MYD11A2 night LST (°C, ~01:30 local time), per-pixel median of the
                     8-day composites in the same summers
  built_up_fraction  ESA WorldCover v200 (2021): share of 10 m pixels classed Built-up (50)
  building_height_m  JRC GHSL GHS-BUILT-H 2018: mean building height
  water_distance_m   distance to permanent water (JRC Global Surface Water, occurrence >= 50 %)
  elevation_m        Copernicus GLO-30 DEM
  population         WorldPop 100 m (2020): people in the cell (mean density x cell area)

Summers: a year Y means Jun-Aug Y in the north and Dec (Y-1) to Feb Y in the south, so
--years 2023 2024 2025 in the south gives Dec 2022-Feb 2023, Dec 2023-Feb 2024 and Dec 2024-Feb 2025.
Each band is reduced separately, so a band with no data in a cell (e.g. no cloud-free Landsat
pixel) leaves only that column empty; population and the other columns are kept.

What changed from the first version (for accuracy and other cities):
  - several summers (median) instead of one, and the hemisphere's summer is picked automatically
  - a buffer around the city so there is rural land to compare against (urban heat island)
  - extra drivers: albedo, building height, water distance, elevation, night temperature
  - UTM zone and WorldPop coverage are worked out from the bounding box (no Egypt-only settings)
  - built-up share uses reduceResolution + reproject, so it really is a 10 m -> 100 m share
"""
import argparse
import math
import os
import sys

import ee

# Your Google Cloud project registered for Earth Engine.
# Override without editing code:  $env:EE_PROJECT = "other-project-id"   (PowerShell)
PROJECT = os.environ.get("EE_PROJECT", "urbanlens-517309")
DEFAULT_YEARS = [2023, 2024, 2025]
CELL_M = 1000            # grid cell size in metres
BUFFER_KM = 5            # extra ring around the bbox so there are rural reference cells
POP_YEAR = 2020          # latest WorldPop global 100 m year

# [west, south, east, north] in degrees. Add more cities here, or use --name/--bbox.
CITIES = {
    "Cairo":      [31.15, 29.95, 31.45, 30.15],
    "Alexandria": [29.80, 31.10, 30.05, 31.30],
    "Giza":       [31.05, 29.95, 31.25, 30.08],
}

COLUMNS = ["lat", "lon", "temperature_c", "ndvi", "albedo", "lst_night_c", "built_up_fraction",
           "building_height_m", "water_distance_m", "elevation_m", "population"]
BANDS = ["temperature_c", "ndvi", "albedo", "lst_night_c", "built_up_fraction",
         "building_height_m", "water_distance_m", "elevation_m", "pop_density"]


def utm_epsg(lon: float, lat: float) -> str:
    zone = int(math.floor((lon + 180) / 6)) + 1
    return f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"


def summer_months(lat: float):
    return (6, 8) if lat >= 0 else (12, 2)      # Jun-Aug north, Dec-Feb south


def season_ranges(years, months):
    """[(start, end), ...] ISO dates, one continuous season per year; end is exclusive.

    If the months wrap the new year (e.g. 12 -> 2), season Y runs from month m0 of Y-1 to the end
    of month m1 of Y. Example: (2024, (12, 2)) -> ("2023-12-01", "2024-03-01").
    """
    m0, m1 = months
    if not (1 <= m0 <= 12 and 1 <= m1 <= 12):
        raise ValueError(f"Months must be 1..12, got {months}")
    out = []
    for y in sorted(set(years)):
        start_year = y - 1 if m0 > m1 else y
        end_year, end_month = (y + 1, 1) if m1 == 12 else (y, m1 + 1)
        out.append((f"{start_year}-{m0:02d}-01", f"{end_year}-{end_month:02d}-01"))
    return out


def date_filter(years, months):
    """ee.Filter that keeps images inside any of the per-year seasons (no seasons mixed)."""
    filters = [ee.Filter.date(a, b) for a, b in season_ranges(years, months)]
    return filters[0] if len(filters) == 1 else ee.Filter.Or(*filters)


def landsat(region, years, months):
    def prep(img):
        qa = img.select("QA_PIXEL")
        clear = qa.bitwiseAnd(0b11110).eq(0)          # dilated cloud, cirrus, cloud, shadow bits
        lst = img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15).rename("temperature_c")
        sr = img.select(["SR_B2", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]).multiply(0.0000275).add(-0.2)
        ndvi = sr.normalizedDifference(["SR_B5", "SR_B4"]).rename("ndvi")
        albedo = sr.expression(
            "0.356*b2 + 0.130*b4 + 0.373*b5 + 0.085*b6 + 0.072*b7 - 0.0018",
            {"b2": sr.select("SR_B2"), "b4": sr.select("SR_B4"), "b5": sr.select("SR_B5"),
             "b6": sr.select("SR_B6"), "b7": sr.select("SR_B7")}).rename("albedo")
        return lst.addBands(ndvi).addBands(albedo).updateMask(clear)

    col = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
           .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
           .filterBounds(region).filter(date_filter(years, months))
           .filter(ee.Filter.lt("CLOUD_COVER", 60))
           .map(prep))
    return col.median()


def night_lst(region, years, months):
    col = (ee.ImageCollection("MODIS/061/MYD11A2").filterBounds(region)
           .filter(date_filter(years, months)).select("LST_Night_1km"))
    # LST_Night_1km is in kelvin x 50 (scale 0.02); median to match the Landsat composite
    return col.median().multiply(0.02).subtract(273.15).rename("lst_night_c")


def share_at_100m(mask_img, crs):
    """Fraction (0..1) of fine pixels that are 1, aggregated properly to 100 m."""
    return (mask_img.unmask(0)
            .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=1024)
            .reproject(crs=crs, scale=100))


def build_image(region, years, months, crs):
    land = landsat(region, years, months)
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    built = share_at_100m(wc.eq(50), crs).rename("built_up_fraction")
    height = (ee.Image("JRC/GHSL/P2023A/GHS_BUILT_H/2018").select("built_height")
              .rename("building_height_m"))
    water = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").gte(50).unmask(0)
    water_dist = (water.fastDistanceTransform(512).sqrt()
                  .multiply(ee.Image.pixelArea().sqrt())
                  .reproject(crs=crs, scale=30)
                  .rename("water_distance_m"))
    dem = (ee.ImageCollection("COPERNICUS/DEM/GLO30").filterBounds(region).select("DEM")
           .mosaic().rename("elevation_m"))
    # WorldPop pixels are 3 arc-seconds (~92 x 80 m at Cairo), not 100 x 100 m. Summing 100 m samples of
    # "people per pixel" would undercount by ~25 %, so convert to people per m2 in WorldPop's own grid
    # and multiply the cell's mean density by the cell area later.
    wp = (ee.ImageCollection("WorldPop/GP/100m/pop").filterBounds(region)
          .filter(ee.Filter.eq("year", POP_YEAR)))
    wp_proj = wp.first().select("population").projection()
    pop_density = (wp.mosaic().select("population")
                   .divide(ee.Image.pixelArea().reproject(wp_proj))
                   .rename("pop_density"))
    return (land.addBands(night_lst(region, years, months)).addBands(built).addBands(height)
            .addBands(water_dist).addBands(dem).addBands(pop_density))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("city", nargs="?", default="Cairo", help=f"one of {', '.join(CITIES)}")
    ap.add_argument("--name", help="name for a new city (with --bbox)")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"))
    ap.add_argument("--years", nargs="+", type=int, default=DEFAULT_YEARS)
    ap.add_argument("--months", nargs=2, type=int, metavar=("FROM", "TO"),
                    help="default: local summer (6 8 north, 12 2 south)")
    ap.add_argument("--cell", type=int, default=CELL_M, help="cell size in metres")
    ap.add_argument("--buffer-km", type=float, default=BUFFER_KM)
    ap.add_argument("--bucket", help="export to this Cloud Storage bucket instead of Google Drive")
    ap.add_argument("--folder", default="uhi_mas", help="Google Drive folder")
    a = ap.parse_args()

    if a.bbox:
        name, (w, s, e, n) = (a.name or "custom"), a.bbox
    elif a.city in CITIES:
        name, (w, s, e, n) = a.city, CITIES[a.city]
    else:
        sys.exit(f"Unknown city '{a.city}'. Use one of {', '.join(CITIES)} or --name X --bbox W S E N")

    ee.Initialize(project=PROJECT)
    cx, cy = (w + e) / 2, (s + n) / 2
    crs = utm_epsg(cx, cy)
    months = tuple(a.months) if a.months else summer_months(cy)
    region = ee.Geometry.Rectangle([w, s, e, n]).buffer(a.buffer_km * 1000).bounds()

    image = build_image(region, a.years, months, crs)
    proj = ee.Projection(crs).atScale(a.cell)
    grid = region.coveringGrid(proj)
    # Reduce each band on its own so a masked pixel in one band (e.g. cloud in Landsat) can never
    # remove valid pixels of another band (e.g. population) from the same cell.
    stats = grid
    for band in BANDS:
        stats = image.select(band).reduceRegions(
            collection=stats, reducer=ee.Reducer.mean().setOutputs([band]), scale=100, crs=crs)

    def finish(f):
        c = f.geometry().centroid(1).transform("EPSG:4326", 1).coordinates()
        props = {"lon": c.get(0), "lat": c.get(1)}
        for band in BANDS:
            if band != "pop_density":
                props[band] = f.get(band)
        # people = mean people per m2 x cell area in m2 (stays empty if there is no WorldPop data)
        # (IsEqual-to-null test, not a truthiness test, so cells with 0 people stay 0 and are not blanked)
        dens = f.get("pop_density")
        props["population"] = ee.Algorithms.If(
            ee.Algorithms.IsEqual(dens, None), None, ee.Number(dens).multiply(f.geometry().area(1)))
        return ee.Feature(None, props)

    out = stats.map(finish)
    # Year range in the file name, so the new CSV never overwrites an older cairo.csv in data/
    prefix = f"{name.lower().replace(' ', '_')}_{min(a.years)}_{max(a.years)}"
    kw = dict(collection=out, description=f"uhi_{prefix}", fileNamePrefix=prefix,
              fileFormat="CSV", selectors=COLUMNS)
    task = (ee.batch.Export.table.toCloudStorage(bucket=a.bucket, **kw) if a.bucket
            else ee.batch.Export.table.toDrive(folder=a.folder, **kw))
    task.start()
    print(f"Export started for {name}: years {a.years}, months {months[0]}-{months[1]}, {crs}, "
          f"{a.cell} m cells, +{a.buffer_km} km buffer, project {PROJECT}.")
    print("Watch it at https://code.earthengine.google.com/tasks then download "
          f"{prefix}.csv from {'gs://' + a.bucket if a.bucket else 'Google Drive/' + a.folder}.")


if __name__ == "__main__":
    main()

# Notes
# - population = mean WorldPop density (people per m2, in its own grid) x cell area; an estimate.
# - Cells with no clear Landsat pixel have empty temperature/NDVI/albedo only; other columns are kept.
# - Night LST is 1 km MODIS data, coarser than the Landsat day temperature (30 m resampled to 100 m).
# - If Earth Engine reports an error about an asset or band name, paste it to the assistant.
