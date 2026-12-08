"""Step 1: HLS S30 B11, Copernicus GLO-30 DEM and scene metadata from Google Earth Engine.

Per site (area = bounds of a 5 km buffer around the centre, UTM, 30 m):
  A. Copernicus GLO-30 DEM reprojected to the analysis grid
  B. Daily HLS S30 v2.0 B11: scenes with cloud cover <= 20 % and spatial coverage >= 90 %; pixels with Fmask
     bits 0-5 clear (cirrus, cloud, adjacent cloud, cloud shadow, snow/ice, water); granules of the same day
     mosaicked; a date is kept if it has >= 100 valid pixels and >= 10 % of the area
  C. Scene metadata (solar azimuth and zenith of the granule with the most valid pixels) and a valid-pixel report

The files are exported to the Google Drive folder "<site>_nowater" (Earth Engine export tasks). Copy them into
DATA_DIR/<site>/nowater before step 2.

Run:  python step1_download_HLS_DEM.py [site ...]
"""

from __future__ import annotations

import sys
import time

import ee

import config as cfg

PAUSE_S = 0.25


def existing_tasks() -> set[str]:
    return {t.get("description") for t in ee.data.getTaskList()
            if t.get("state") in {"READY", "RUNNING", "COMPLETED"} and t.get("description")}


def valid_non_water_mask(image: ee.Image) -> ee.Image:
    return image.select("Fmask").bitwiseAnd(cfg.FMASK_CLEAR_BITS).eq(0).And(image.select("B11").mask().gt(0))


def run_site(info: cfg.SiteInfo, done: set[str]) -> None:
    crs = f"EPSG:{info.epsg}"
    folder = info.prefix
    roi = ee.Geometry.Point(list(info.center)).buffer(cfg.BUFFER_DISTANCE_M, maxError=1).bounds(maxError=1)

    def submit_image(image, description):
        if description in done:
            print(f"  [skip existing] {description}")
            return
        ee.batch.Export.image.toDrive(image=image, description=description, folder=folder,
                                      fileNamePrefix=description, region=roi, crs=crs, scale=cfg.SCALE_M,
                                      maxPixels=int(1e13), fileFormat="GeoTIFF",
                                      formatOptions={"cloudOptimized": True, "noData": cfg.NODATA}).start()
        print(f"  [submitted] {description}")
        time.sleep(PAUSE_S)

    def submit_table(collection, description):
        if description in done:
            print(f"  [skip existing] {description}")
            return
        ee.batch.Export.table.toDrive(collection=collection, description=description, folder=folder,
                                      fileNamePrefix=description, fileFormat="CSV").start()
        print(f"  [submitted] {description}")
        time.sleep(PAUSE_S)

    print(f"\n=== {info.name} ===")
    dem = (ee.ImageCollection(cfg.DEM_COLLECTION).filterBounds(roi).select("DEM").mosaic().clip(roi)
           .toFloat().reproject(crs=crs, scale=cfg.SCALE_M))
    submit_image(dem, f"{info.prefix}_CopernicusGLO30_DEM")

    def attach_count(image):
        count = (ee.Image.constant(1).rename("valid").updateMask(valid_non_water_mask(image))
                 .reduceRegion(ee.Reducer.count(), roi, cfg.SCALE_M, maxPixels=int(1e13)).get("valid"))
        return image.set("roi_valid_b11_pixels", ee.Number(ee.Algorithms.If(count, count, 0)))

    collection = (ee.ImageCollection(cfg.HLS_COLLECTION).filterBounds(roi).filterDate(cfg.START_DATE, cfg.END_DATE)
                  .filter(ee.Filter.lte("CLOUD_COVERAGE", cfg.MAX_CLOUD_COVERAGE))
                  .filter(ee.Filter.gte("SPATIAL_COVERAGE", cfg.MIN_SPATIAL_COVERAGE))
                  .map(attach_count).filter(ee.Filter.gt("roi_valid_b11_pixels", 0)).sort("system:time_start"))
    dates = (ee.List(collection.aggregate_array("system:time_start"))
             .map(lambda ms: ee.Date(ms).format("YYYY-MM-dd")).distinct().getInfo())
    reference = int(ee.Image.constant(1).rename("r").clip(roi)
                    .reduceRegion(ee.Reducer.count(), roi, cfg.SCALE_M, maxPixels=int(1e13)).get("r").getInfo() or 0)
    print(f"  dates with qualifying granules: {len(dates)}, pixels in the area: {reference}")

    quality, metadata = [], []
    for k, date_text in enumerate(dates, start=1):
        day = ee.Date(date_text)
        day_col = collection.filterDate(day, day.advance(1, "day"))
        if int(day_col.size().getInfo()) == 0:
            continue
        meta = ee.Image(day_col.sort("roi_valid_b11_pixels", False).first())
        daily = (day_col.map(lambda im: im.select("B11").updateMask(valid_non_water_mask(im)).rename("B11")
                             .copyProperties(im, ["system:time_start"]))
                 .mosaic().clip(roi))
        valid = int(daily.reduceRegion(ee.Reducer.count(), roi, cfg.SCALE_M, maxPixels=int(1e13))
                    .get("B11").getInfo() or 0)
        snow = int(day_col.map(lambda im: im.select("Fmask").bitwiseAnd(1 << 4).neq(0).rename("snow")).max()
                   .clip(roi).reduceRegion(ee.Reducer.sum(), roi, cfg.SCALE_M, maxPixels=int(1e13))
                   .get("snow").getInfo() or 0)
        fraction = valid / reference
        keep = valid >= cfg.MIN_VALID_PIXELS and fraction >= cfg.MIN_VALID_FRACTION
        compact = date_text.replace("-", "")
        quality.append(ee.Feature(None, {"date": compact, "n_granules_mosaicked": int(day_col.size().getInfo()),
                                         "valid_non_water_pixels": valid, "reference_pixels": reference,
                                         "valid_fraction": fraction, "fmask_snow_pixels": snow,
                                         "decision": "keep" if keep else "reject"}))
        print(f"  [{k}/{len(dates)} {'keep' if keep else 'reject'}] {date_text}: valid={valid}, fraction={fraction:.3f}")
        if not keep:
            continue
        zenith = ee.Number(meta.get("MEAN_SUN_ZENITH_ANGLE"))
        metadata.append(ee.Feature(None, {
            "date": compact, "datetime_utc": meta.date().format("YYYY-MM-dd HH:mm:ss"),
            "scene_id": meta.get("system:index"), "sun_azimuth": meta.get("MEAN_SUN_AZIMUTH_ANGLE"),
            "sun_zenith": zenith, "sun_altitude": ee.Number(90).subtract(zenith),
            "cloud_coverage": meta.get("CLOUD_COVERAGE"), "spatial_coverage": meta.get("SPATIAL_COVERAGE"),
            "metadata_roi_valid_pixels": meta.get("roi_valid_b11_pixels"),
            "valid_non_water_pixels": valid, "valid_fraction": fraction, "fmask_snow_pixels": snow}))
        submit_image(daily.select("B11"), f"{info.prefix}_HLSS30_B11_{compact}")

    submit_table(ee.FeatureCollection(quality), f"{info.prefix}_valid_pixel_report")
    submit_table(ee.FeatureCollection(metadata), f"{info.prefix}_scene_metadata")


def main() -> None:
    ee.Initialize(project=cfg.GEE_PROJECT)
    done = existing_tasks()
    for info in cfg.sites_from_args(sys.argv[1:]):
        run_site(info, done)
    print("\nTasks submitted; monitor them at https://code.earthengine.google.com/tasks")


if __name__ == "__main__":
    main()
