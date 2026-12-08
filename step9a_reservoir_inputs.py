"""Step 9a: inputs of the reservoir evaluation (Section II-E of the paper).

The reservoir data are prepared with the same scene rules and the same IC as the mountain sites (steps 1 and 2); only
the water surface is kept in B11 so that reference land and water can be compared.

For each reservoir in config.RESERVOIRS (AOI = largest JRC GSW maximum-extent water body + 300 m, UTM 52N, 30 m):
  download   grid: the JRC GSW maximum water extent downloaded over the AOI (EPSG:32652, 30 m) fixes the grid of every
             other raster. HLS S30 v2.0 granules over the AOI from START_DATE to END_DATE with CLOUD_COVERAGE <= 20 %,
             SPATIAL_COVERAGE >= 90 % and at least one valid AOI pixel (Fmask bits 0-5 clear and B11 valid, counted at
             30 m), as step 1. For each date, the daily mosaic of the step 1 mask (bits 0-5 clear) is counted; the
             date is kept when it has >= 100 valid pixels and >= 10 % of the AOI pixels. For a kept date the script
             saves B11 of the same granules with Fmask bits 0-4 masked (cirrus, cloud, adjacent cloud, cloud shadow,
             snow/ice; the water surface KEPT) and the Fmask water flag (bit 5; 1 = water, 0 = not water, 255 = no
             data) of the same mosaic. Solar angles: the granule with the most valid AOI pixels, as step 1. Also the
             Copernicus GLO-30 DEM over the AOI + 0.03 deg (~3 km, for cast shadows).
  hillshade  IC exactly as step 2: dates whose solar altitude exceeds the noon maximum for the AOI centre latitude
             + SOLAR_ALTITUDE_TOLERANCE (or with an invalid azimuth) get no IC and are left out of the analysis;
             ArcGIS Hillshade(SHADOWS, z factor 1) over the padded DEM with snap raster, cell size and output
             coordinate system of the B11 grid and BILINEAR resampling; IC = hillshade / 255, no data where B11 is
             no data. Saved as one stack per reservoir (ic_stack.npz, read by step 9b). Also the DEM on the B11 grid
             (bilinear), used by step 9b to find the reservoir surface.
  levels     daily water levels (EL. m) of the K-water multipurpose dams from the MyWater portal
  lidar      minimum and maximum elevation of a 1 m LiDAR bed terrain within each 30 m HLS pixel. The LiDAR used in
             the paper was provided by K-water and cannot be redistributed; supply your own raster.

Outputs under DATA_DIR/<reservoir> (see config.py):
  full_surface/<reservoir>_HLSS30_B11_<yyyymmdd>.tif, <reservoir>_scene_metadata.csv, <reservoir>_valid_pixel_report.csv
  fmask_water/<reservoir>_fmaskwater_<yyyymmdd>.tif
  water_validation_inputs/gsw_max_extent.tif, dem_utm.tif, dem_grid.tif, lidar_min.tif, lidar_max.tif
  water_validation_inputs/ic_stack.npz   ic (dates x rows x cols, float32), dates (analyzed), skipped (angle check)
  <reservoir lower case>_level_combined.csv

Requires earthengine-api and requests (download, levels) and ArcGIS Pro with Spatial Analyst (hillshade, lidar).
Run:  python step9a_reservoir_inputs.py download [reservoir ...]
      python step9a_reservoir_inputs.py hillshade [reservoir ...]      (ArcGIS Pro Python)
      python step9a_reservoir_inputs.py levels
      python step9a_reservoir_inputs.py lidar <reservoir> <lidar raster> [EPSG of the LiDAR if its header is wrong]
"""

from __future__ import annotations

import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg

PAD_DEG, WORKERS = 0.03, 8
GSW = "JRC/GSW1_4/GlobalSurfaceWater"
FMASK_KEEP_WATER = 31          # Fmask bits 0-4 must be 0 in the saved B11 (bit 5, water, kept)


def folders(name: str) -> dict[str, Path]:
    root = cfg.DATA_DIR / name
    f = {"b11": root / cfg.RESERVOIR_B11_DIR, "fmask": root / cfg.RESERVOIR_FMASK_DIR,
         "inp": root / "water_validation_inputs"}
    for p in f.values():
        p.mkdir(parents=True, exist_ok=True)
    return f


def ic_file(name: str) -> Path:
    return cfg.DATA_DIR / name / "water_validation_inputs" / "ic_stack.npz"


def b11_files(name: str) -> dict[str, Path]:
    pat = re.compile(rf"{name}_HLSS30_B11_(\d{{8}})\.tif$")
    return {m.group(1): p for p in (cfg.DATA_DIR / name / cfg.RESERVOIR_B11_DIR).glob("*.tif")
            if (m := pat.search(p.name))}


def get(url: str, path: Path) -> None:
    import requests
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=600)
            r.raise_for_status()
            path.write_bytes(r.content)
            return
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(5)


# ------------------------------------------------------------------ download (Earth Engine)
def valid_non_water_mask(image):
    """Step 1 mask: Fmask bits 0-5 clear and B11 valid."""
    return image.select("Fmask").bitwiseAnd(cfg.FMASK_CLEAR_BITS).eq(0).And(image.select("B11").mask().gt(0))


def download(name: str) -> None:
    import ee
    import rasterio
    f = folders(name)
    aoi = cfg.RESERVOIRS[name][0]
    roi = ee.Geometry.Rectangle(aoi)
    # grid of every raster: the GSW maximum extent over the AOI (EPSG:32652, 30 m)
    gsw_tif = f["inp"] / "gsw_max_extent.tif"
    if not gsw_tif.exists():
        get(ee.Image(GSW).select("max_extent").unmask(0).toByte().getDownloadURL(
            {"region": roi, "crs": f"EPSG:{cfg.RESERVOIR_EPSG}", "scale": cfg.SCALE_M, "format": "GEO_TIFF"}), gsw_tif)
    with rasterio.open(gsw_tif) as t:
        tr = t.transform
        grid = {"crs": f"EPSG:{cfg.RESERVOIR_EPSG}", "crs_transform": [tr.a, 0, tr.c, 0, tr.e, tr.f],
                "dimensions": f"{t.width}x{t.height}", "format": "GEO_TIFF"}
    if not (f["inp"] / "dem_utm.tif").exists():
        pad = ee.Geometry.Rectangle([aoi[0] - PAD_DEG, aoi[1] - PAD_DEG, aoi[2] + PAD_DEG, aoi[3] + PAD_DEG])
        dem = ee.ImageCollection(cfg.DEM_COLLECTION).select("DEM").mosaic().toFloat()
        get(dem.getDownloadURL({"crs": f"EPSG:{cfg.RESERVOIR_EPSG}", "scale": cfg.SCALE_M, "region": pad,
                                "format": "GEO_TIFF"}), f["inp"] / "dem_utm.tif")

    def attach_count(image):
        count = (ee.Image.constant(1).rename("valid").updateMask(valid_non_water_mask(image))
                 .reduceRegion(ee.Reducer.count(), roi, cfg.SCALE_M, maxPixels=int(1e13), tileScale=4).get("valid"))
        return image.set("roi_valid_b11_pixels", ee.Number(ee.Algorithms.If(count, count, 0)))

    collection = (ee.ImageCollection(cfg.HLS_COLLECTION).filterBounds(roi).filterDate(cfg.START_DATE, cfg.END_DATE)
                  .filter(ee.Filter.lte("CLOUD_COVERAGE", cfg.MAX_CLOUD_COVERAGE))
                  .filter(ee.Filter.gte("SPATIAL_COVERAGE", cfg.MIN_SPATIAL_COVERAGE))
                  .map(attach_count).filter(ee.Filter.gt("roi_valid_b11_pixels", 0)).sort("system:time_start"))
    dates = (ee.List(collection.aggregate_array("system:time_start"))
             .map(lambda ms: ee.Date(ms).format("YYYYMMdd")).distinct().getInfo())
    reference = int(ee.Image.constant(1).rename("r").clip(roi)
                    .reduceRegion(ee.Reducer.count(), roi, cfg.SCALE_M, maxPixels=int(1e13)).get("r").getInfo() or 0)
    print(f"{name}: {len(dates)} dates with qualifying granules, AOI pixels {reference}", flush=True)
    meta_csv = f["b11"] / f"{name}_scene_metadata.csv"
    rep_csv = f["b11"] / f"{name}_valid_pixel_report.csv"
    done = set(pd.read_csv(rep_csv, dtype={"date": str}).date) if rep_csv.exists() else set()

    def fetch(d: str):
        t0 = ee.Date.parse("YYYYMMdd", d)
        day_col = collection.filterDate(t0, t0.advance(1, "day"))
        meta = ee.Image(day_col.sort("roi_valid_b11_pixels", False).first())
        daily = (day_col.map(lambda im: im.select("B11").updateMask(valid_non_water_mask(im)).rename("B11"))
                 .mosaic().clip(roi))
        info = ee.Dictionary({
            "n": day_col.size(),
            "valid": daily.reduceRegion(ee.Reducer.count(), roi, cfg.SCALE_M, maxPixels=int(1e13)).get("B11"),
            "scene_id": meta.get("system:index"), "datetime_utc": meta.date().format("YYYY-MM-dd HH:mm:ss"),
            "az": meta.get("MEAN_SUN_AZIMUTH_ANGLE"), "zen": meta.get("MEAN_SUN_ZENITH_ANGLE"),
            "cloud": meta.get("CLOUD_COVERAGE"), "spatial": meta.get("SPATIAL_COVERAGE"),
            "meta_valid": meta.get("roi_valid_b11_pixels")}).getInfo()
        valid = int(info["valid"] or 0)
        frac = valid / reference
        keep = valid >= cfg.MIN_VALID_PIXELS and frac >= cfg.MIN_VALID_FRACTION
        rep = {"date": d, "n_granules_mosaicked": info["n"], "valid_non_water_pixels": valid,
               "reference_pixels": reference, "valid_fraction": frac, "decision": "keep" if keep else "reject"}
        meta_row = None
        if keep:
            b11 = (day_col.map(lambda im: im.select("B11").updateMask(
                im.select("Fmask").bitwiseAnd(FMASK_KEEP_WATER).eq(0))).mosaic().unmask(cfg.NODATA).toFloat())
            wat = (day_col.map(lambda im: im.select("Fmask").rightShift(5).bitwiseAnd(1).toByte())
                   .mosaic().unmask(255).toByte())
            get(b11.getDownloadURL(grid), f["b11"] / f"{name}_HLSS30_B11_{d}.tif")
            get(wat.getDownloadURL(grid), f["fmask"] / f"{name}_fmaskwater_{d}.tif")
            meta_row = {"date": d, "datetime_utc": info["datetime_utc"], "scene_id": info["scene_id"],
                        "sun_azimuth": info["az"], "sun_zenith": info["zen"], "sun_altitude": 90 - info["zen"],
                        "cloud_coverage": info["cloud"], "spatial_coverage": info["spatial"],
                        "metadata_roi_valid_pixels": info["meta_valid"], "valid_non_water_pixels": valid,
                        "valid_fraction": frac}
        return rep, meta_row

    todo = [d for d in dates if d not in done]
    reps, metas = [], []
    with ThreadPoolExecutor(WORKERS) as pool:
        futs = {pool.submit(fetch, d): d for d in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                rep, mr = fut.result()
            except Exception as ex:  # noqa: BLE001 - the date is retried on the next run
                print(f"  {name} {futs[fut]} failed: {ex}", flush=True)
                continue
            reps.append(rep)
            if mr:
                metas.append(mr)
            if i % 50 == 0 or i == len(todo):
                for csv, rows in ((rep_csv, reps), (meta_csv, metas)):
                    old = pd.read_csv(csv, dtype={"date": str}) if csv.exists() else pd.DataFrame()
                    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).sort_values("date").to_csv(csv, index=False)
                reps, metas = [], []
                print(f"  {name}: {i}/{len(todo)}", flush=True)
    r = pd.read_csv(rep_csv, dtype={"date": str})
    print(f"{name}: kept {int((r.decision == 'keep').sum())} of {len(r)} dates, GSW and DEM saved", flush=True)


# ------------------------------------------------------------------ hillshade (ArcGIS Pro)
def noon_max_altitude(doy, lat):
    """Solar altitude at local noon (Cooper declination), as the check of step 2."""
    dec = 23.44 * np.sin(np.radians(360.0 * (284.0 + doy) / 365.0))
    return 90.0 - np.abs(lat - dec)


def hillshade(name: str, out: Path | None = None) -> None:
    """IC stack of every kept date that passes the angle check (out: alternative output file, for tests)."""
    import arcpy
    import rasterio
    from arcpy.sa import Hillshade
    f = folders(name)
    dem = f["inp"] / "dem_utm.tif"
    meta = pd.read_csv(f["b11"] / f"{name}_scene_metadata.csv", dtype={"date": str})
    meta["date"] = meta["date"].str.replace(".0", "", regex=False).str.replace("-", "").str.zfill(8)
    meta = meta.drop_duplicates("date").sort_values("date")
    files = {d: f["b11"] / f"{name}_HLSS30_B11_{d}.tif" for d in meta.date}
    meta = meta[[files[d].exists() for d in meta.date]]
    first = str(files[meta.date.iloc[0]])
    aoi = cfg.RESERVOIRS[name][0]
    lat = (aoi[1] + aoi[3]) / 2
    arcpy.CheckOutExtension("Spatial")
    arcpy.ResetEnvironments()
    arcpy.env.overwriteOutput = True
    tpl = arcpy.Describe(first)
    if not (f["inp"] / "dem_grid.tif").exists():      # DEM on the B11 grid (reservoir surface in step 9b)
        arcpy.env.extent, arcpy.env.snapRaster = tpl.extent, first
        arcpy.management.ProjectRaster(str(dem), str(f["inp"] / "dem_grid.tif"), tpl.spatialReference, "BILINEAR",
                                       f"{tpl.meanCellWidth} {tpl.meanCellHeight}")
        arcpy.ResetEnvironments()
        arcpy.env.overwriteOutput = True
    arcpy.env.resamplingMethod = "BILINEAR"
    ll = arcpy.Point(tpl.extent.XMin, tpl.extent.YMin)
    ds, ics, skipped = [], [], []
    for r in meta.itertuples(index=False):
        d, az, alt = r.date, float(r.sun_azimuth), float(r.sun_altitude)
        doy = pd.Timestamp(d).dayofyear
        if not (np.isfinite(az) and np.isfinite(alt) and 0 <= az < 360
                and 0 < alt <= noon_max_altitude(doy, lat) + cfg.SOLAR_ALTITUDE_TOLERANCE):
            skipped.append(d)
            continue
        arcpy.env.snapRaster = arcpy.env.cellSize = str(files[d])
        arcpy.env.outputCoordinateSystem = tpl.spatialReference
        arcpy.env.mask = None
        arcpy.env.extent = str(dem)          # shadows cast over the padded DEM, as in step 2
        hs = Hillshade(in_raster=str(dem), azimuth=az, altitude=alt, model_shadows="SHADOWS", z_factor=1)
        a = arcpy.RasterToNumPyArray(hs, lower_left_corner=ll, ncols=int(tpl.width), nrows=int(tpl.height),
                                     nodata_to_value=-9999).astype(np.float32)
        a[a < 0] = np.nan
        with rasterio.open(files[d]) as src:
            b = src.read(1).astype(np.float64)
            if src.nodata is not None:
                b[b == src.nodata] = np.nan
        b[(b == cfg.NODATA) | ~np.isfinite(b)] = np.nan
        a[~np.isfinite(b)] = np.nan          # IC only where B11 is valid
        ds.append(d)
        ics.append(a / 255.0)
        if len(ds) % 50 == 0:
            print(f"    {name} {len(ds)}/{len(meta)} {d}", flush=True)
    np.savez_compressed(out or ic_file(name), ic=np.stack(ics), dates=np.array(ds), skipped=np.array(skipped))
    print(f"{name}: IC of {len(ds)} dates, {len(skipped)} failing the angle check {skipped}", flush=True)


# ------------------------------------------------------------------ water levels (K-water MyWater)
def levels() -> None:
    import requests
    url = "https://www.water.or.kr/kor/realtime/sumun/ajaxProc.do"
    page = "https://www.water.or.kr/kor/realtime/sumun/index.do?mode=period&menuId=13_91_93_95"
    s = requests.Session()
    s.get(page, timeout=60)
    rows, start = [], pd.Timestamp(cfg.RESERVOIR_START)
    end_all = pd.Timestamp(cfg.RESERVOIR_END) - pd.Timedelta(days=1)
    while start <= end_all:
        end = min(start + pd.Timedelta(days=364), end_all)
        r = s.post(url, data={"mode": "getPeriod", "param1": "DATA1", "param2": "1", "param3": "D1",
                              "startDate": start.strftime("%Y-%m-%d"), "endDate": end.strftime("%Y-%m-%d")},
                   headers={"X-Requested-With": "XMLHttpRequest", "Referer": page}, timeout=120)
        r.raise_for_status()
        js = r.json()
        col = {d["DAM_NM"]: f"COL{d['RNUM']}" for d in js["damList"]}
        for p in js["periodList"]:
            rows.append({"date": p["SDATE"], **{n: p.get(col.get(dam, ""), None) for n, (_, dam) in cfg.RESERVOIRS.items()}})
        print(f"  levels {start.date()} - {end.date()}", flush=True)
        start = end + pd.Timedelta(days=1)
        time.sleep(1)
    t = pd.DataFrame(rows).drop_duplicates("date").sort_values("date")
    for n in cfg.RESERVOIRS:
        (cfg.DATA_DIR / n).mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"date": pd.to_datetime(t["date"]).dt.strftime("%Y-%m-%d"),
                      f"{n.lower()}_level_m": pd.to_numeric(t[n], errors="coerce")}).to_csv(
            cfg.DATA_DIR / n / f"{n.lower()}_level_combined.csv", index=False)
    print(f"levels of {len(cfg.RESERVOIRS)} reservoirs saved", flush=True)


# ------------------------------------------------------------------ LiDAR bed terrain (ArcGIS Pro)
def lidar(name: str, path: Path, epsg: int | None) -> None:
    import arcpy
    from arcpy.sa import Aggregate
    arcpy.CheckOutExtension("Spatial")
    arcpy.env.overwriteOutput = True
    f = folders(name)
    files = b11_files(name)
    first = str(files[sorted(files)[0]])
    tpl = arcpy.Describe(first)
    src = path
    if epsg:      # header with a wrong coordinate system: define the true one on a copy
        src = f["inp"] / "lidar_src_defined.tif"
        arcpy.management.CopyRaster(str(path), str(src))
        arcpy.management.DefineProjection(str(src), arcpy.SpatialReference(epsg))
    utm = f["inp"] / "lidar_utm1m.tif"
    arcpy.env.snapRaster, arcpy.env.extent = first, tpl.extent
    arcpy.management.ProjectRaster(str(src), str(utm), tpl.spatialReference, "BILINEAR", "1 1")   # 30 x 30 cells per pixel
    for stat in ("MINIMUM", "MAXIMUM"):
        Aggregate(str(utm), 30, stat, "TRUNCATE", "DATA").save(str(f["inp"] / f"lidar_{stat[:3].lower()}.tif"))
    arcpy.ClearEnvironment("snapRaster"); arcpy.ClearEnvironment("extent")
    arcpy.management.Delete(str(utm))
    if src != path:
        arcpy.management.Delete(str(src))
    print(f"{name}: lidar_min.tif and lidar_max.tif saved", flush=True)


def main() -> None:
    cmd, args = sys.argv[1], [a for a in sys.argv[2:] if not a.startswith("-")]
    if cmd == "download":
        import ee
        ee.Initialize(project=cfg.GEE_PROJECT)
        for n in args or list(cfg.RESERVOIRS):
            download(n)
    elif cmd == "hillshade":
        for n in args or list(cfg.RESERVOIRS):
            hillshade(n)
    elif cmd == "levels":
        levels()
    elif cmd == "lidar":
        lidar(args[0], Path(args[1]), int(args[2]) if len(args) > 2 else None)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
