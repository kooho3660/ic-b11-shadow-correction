"""Step 2: illumination condition IC = ArcGIS Hillshade (with shadows) / 255 for every acquisition date.

For each date the hillshade is computed on the site DEM with that date's solar azimuth and altitude (scene
metadata of step 1), with cast and self shadows (model_shadows = SHADOWS, z factor 1), and kept on the pixels with
a valid B11 observation. Dates with an invalid solar geometry (fill values, or an altitude more than 1 deg above
the noon maximum of the date) are skipped.

Requires ArcGIS Pro (arcpy with the Spatial Analyst extension); run it with the ArcGIS Pro Python.

Outputs: DATA_DIR/<site>/nowater/hillshade/<site>_nowater_hillshade_<date>.tif, <site>_nowater_batch_hillshade_summary.csv
Run:  python step2_IC_hillshade.py [site ...]
"""

from __future__ import annotations

import datetime as dt
import sys

import arcpy
import numpy as np
import pandas as pd
from arcpy.sa import ExtractByMask, Hillshade, Raster

import config as cfg

MIN_OVERLAP_PERCENT = 95.0


def max_solar_altitude(date_text: str, latitude: float) -> float:
    """Approximate local-noon solar altitude (Cooper declination)."""
    doy = dt.datetime.strptime(date_text, "%Y%m%d").timetuple().tm_yday
    declination = 23.44 * np.sin(np.radians(360.0 * (284.0 + doy) / 365.0))
    return 90.0 - abs(latitude - declination)


def grid_info(path) -> dict:
    d = arcpy.Describe(str(path))
    return {"rows": int(d.height), "columns": int(d.width), "cell": float(d.meanCellWidth),
            "epsg": int(d.spatialReference.factoryCode or 0), "xmin": float(d.extent.XMin), "ymin": float(d.extent.YMin)}


def to_array(raster, info: dict) -> np.ndarray:
    return arcpy.RasterToNumPyArray(raster, lower_left_corner=arcpy.Point(info["xmin"], info["ymin"]),
                                    ncols=info["columns"], nrows=info["rows"], nodata_to_value=cfg.NODATA).astype(float)


def run_site(info: cfg.SiteInfo) -> None:
    src = info.folder
    out_dir = src / "hillshade"
    out_dir.mkdir(parents=True, exist_ok=True)
    dem = src / f"{info.prefix}_CopernicusGLO30_DEM.tif"
    meta = pd.read_csv(src / f"{info.prefix}_scene_metadata.csv")
    meta["date"] = meta["date"].astype(str).str.replace(".0", "", regex=False).str.replace("-", "").str.zfill(8)
    meta = meta.drop_duplicates("date").sort_values("date")
    print(f"\n=== {info.name}: {len(meta)} dates -> {out_dir}")

    rows = []
    for r in meta.itertuples(index=False):
        date, az, alt = r.date, float(r.sun_azimuth), float(r.sun_altitude)
        alt_max = max_solar_altitude(date, info.center[1])
        b11 = src / f"{info.prefix}_HLSS30_B11_{date}.tif"
        out = out_dir / f"{info.prefix}_hillshade_{date}.tif"
        row = {"date": date, "sun_azimuth": az, "sun_altitude": alt, "maximum_possible_solar_altitude": alt_max}
        if not (np.isfinite(az) and np.isfinite(alt) and 0 <= az < 360 and 0 < alt <= alt_max + cfg.SOLAR_ALTITUDE_TOLERANCE):
            if arcpy.Exists(str(out)):
                arcpy.management.Delete(str(out))
            rows.append(row | {"status": "invalid_solar_geometry"})
            print(f"  [skip] {date}: invalid solar geometry (az={az:.2f}, alt={alt:.2f}, max={alt_max:.2f})")
            continue
        if not arcpy.Exists(str(b11)):
            rows.append(row | {"status": "b11_missing"})
            continue
        try:
            arcpy.env.snapRaster = arcpy.env.cellSize = str(b11)
            arcpy.env.outputCoordinateSystem = arcpy.Describe(str(b11)).spatialReference
            arcpy.env.mask = None
            arcpy.env.extent = str(dem)      # shadows computed over the full DEM
            full = Hillshade(in_raster=str(dem), azimuth=az, altitude=alt, model_shadows="SHADOWS", z_factor=1)
            arcpy.env.extent = str(b11)
            ExtractByMask(full, str(b11)).save(str(out))
            gi, go = grid_info(b11), grid_info(out)
            vb = to_array(Raster(str(b11)), gi)
            vh = to_array(Raster(str(out)), gi)
            ok_b, ok_h = (vb != cfg.NODATA) & np.isfinite(vb), (vh != cfg.NODATA) & np.isfinite(vh)
            overlap = ok_b & ok_h
            pct = 100.0 * overlap.sum() / max(ok_b.sum(), 1)
            same = all(gi[k] == go[k] for k in ("rows", "columns", "epsg")) and np.isclose(gi["cell"], go["cell"])
            status = "grid_mismatch" if not same else "ok" if pct >= MIN_OVERLAP_PERCENT else "check_coverage"
            shade = vh[overlap]
            rows.append(row | {"valid_b11_pixels": int(ok_b.sum()), "valid_overlap_pixels": int(overlap.sum()),
                               "overlap_percent": pct, "topographic_shadow_pixels": int((shade == 0).sum()),
                               "illumination_mean": float(shade.mean()) if shade.size else np.nan, "status": status})
            print(f"  {date}: overlap {pct:.1f} %, shadow {int((shade == 0).sum()):,}, {status}")
        except Exception as error:  # keep going; recorded in the summary
            rows.append(row | {"status": f"error: {error}"})
            print(f"  [error] {date}: {error}")
    summary = pd.DataFrame(rows)
    summary.to_csv(src / f"{info.prefix}_batch_hillshade_summary.csv", index=False)
    print(summary["status"].value_counts().to_string())


def main() -> None:
    arcpy.CheckOutExtension("Spatial")
    arcpy.ResetEnvironments()
    arcpy.env.overwriteOutput = True
    arcpy.env.resamplingMethod = "BILINEAR"
    for info in cfg.sites_from_args(sys.argv[1:]):
        run_site(info)
    arcpy.CheckInExtension("Spatial")


if __name__ == "__main__":
    main()
