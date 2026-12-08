"""Step 4: MSWEP daily precipitation and the antecedent precipitation index anomaly API'.

A. The 0.1 deg MSWEP cells that overlap the site are read from the daily MSWEP V3 NetCDF files in
   config.MSWEP_DIR (<yyyy><ddd>.nc, any sub-folder) for every day from 60 days before the first to the day
   before the last acquisition date, and saved as one CSV per site. MSWEP is distributed by GloH2O
   (https://www.gloh2o.org/mswep/) after registration and is not redistributed here.
B. API per MSWEP cell: API_t = K API_(t-1) + P_t (K = 0.95), taken before the acquisition day, with a 60-day
   warm-up; climatology = mean API over the same circular 30-day window as z (>= 3 values);
   API' = API - climatology. Each pixel takes the nearest MSWEP cell centre.

Outputs: DATA_DIR/<site>/nowater/MSWEP/<site>_nowater_MSWEP_daily_grid.csv
         DATA_DIR/<site>/nowater/API_illumination_scatter/<site>_nowater_HLS_API_condition.csv,
         _pixel_MSWEP_grid_lookup.csv, _API_daily_climatology.csv
Run:  python step4_MSWEP_API.py [site ...]
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform

import common as c
import config as cfg


# ------------------------------------------------------------------ A. MSWEP cells over the site
def aoi_bbox(info: cfg.SiteInfo) -> tuple[float, float, float, float]:
    lon, lat = info.center
    dlat = cfg.BUFFER_DISTANCE_M / 111_320.0
    dlon = cfg.BUFFER_DISTANCE_M / (111_320.0 * np.cos(np.deg2rad(lat)))
    return lon - dlon, lon + dlon, lat - dlat, lat + dlat


def extract_cells(path, info: cfg.SiteInfo) -> list[dict]:
    from netCDF4 import Dataset
    day = datetime.strptime(path.stem, "%Y%j").strftime("%Y%m%d")
    lon_min, lon_max, lat_min, lat_max = aoi_bbox(info)
    with Dataset(path) as ds:
        lat = np.asarray(next(ds.variables[k][:] for k in ("lat", "latitude", "y") if k in ds.variables)).squeeze()
        lon = np.asarray(next(ds.variables[k][:] for k in ("lon", "longitude", "x") if k in ds.variables)).squeeze()
        lon = np.where(lon > 180, lon - 360, lon)
        var = next(ds.variables[k] for k in ("precipitation", "precip", "pr") if k in ds.variables)
        data = np.ma.asarray(var[:]).squeeze()
        rl, rn = float(np.nanmedian(np.abs(np.diff(lat)))), float(np.nanmedian(np.abs(np.diff(lon))))
        li = np.flatnonzero((lat >= lat_min - rl / 2) & (lat <= lat_max + rl / 2))
        ni = np.flatnonzero((lon >= lon_min - rn / 2) & (lon <= lon_max + rn / 2))
        li = li if li.size else np.array([np.nanargmin(np.abs(lat - info.center[1]))])
        ni = ni if ni.size else np.array([np.nanargmin(np.abs(lon - info.center[0]))])
        at = (lambda a, b: data[a, b]) if data.shape == (lat.size, lon.size) else (lambda a, b: data[b, a])
        return [{"date": day, "grid_lat": float(lat[a]), "grid_lon": float(lon[b]),
                 "precip_mm_day": np.nan if np.ma.is_masked(at(a, b)) else float(at(a, b))} for a in li for b in ni]


def mswep_daily(info: cfg.SiteInfo, dates: list[str]):
    out_dir = info.folder / "MSWEP"
    out_dir.mkdir(parents=True, exist_ok=True)
    daily_csv = out_dir / f"{info.prefix}_MSWEP_daily_grid.csv"
    first = datetime.strptime(dates[0], "%Y%m%d").date() - timedelta(days=cfg.API_WARMUP_DAYS)
    last = datetime.strptime(dates[-1], "%Y%m%d").date() - timedelta(days=1)
    files = {p.stem: p for p in cfg.MSWEP_DIR.rglob("*.nc")}
    rows, missing = [], []
    for k in range((last - first).days + 1):
        d = first + timedelta(days=k)
        name = f"{d.year}{d.timetuple().tm_yday:03d}"
        if name in files:
            rows += extract_cells(files[name], info)
        else:
            missing.append(name)
    if missing:
        raise FileNotFoundError(f"{len(missing)} MSWEP daily files missing in {cfg.MSWEP_DIR}, e.g. {missing[:5]}")
    pd.DataFrame(rows).sort_values(["date", "grid_lat", "grid_lon"]).to_csv(daily_csv, index=False)
    return daily_csv


# ------------------------------------------------------------------ B. API
def load_daily(daily_csv) -> pd.DataFrame:
    daily = pd.read_csv(daily_csv)
    daily["date_dt"] = pd.to_datetime(daily["date"].astype(str), format="%Y%m%d")
    daily["precip_mm_day"] = pd.to_numeric(daily["precip_mm_day"], errors="coerce")
    return daily


def build_api_table(daily: pd.DataFrame, study_start, study_end, k: float = cfg.API_K) -> pd.DataFrame:
    """Continuous daily API per MSWEP cell (value before each day), 30-day day-of-year climatology and anomaly."""
    parts = []
    for (glat, glon), g in daily.groupby(["grid_lat", "grid_lon"], sort=True):
        g = g.sort_values("date_dt").drop_duplicates("date_dt", keep="last")
        days = pd.date_range(g["date_dt"].min(), g["date_dt"].max(), freq="D")
        rain = g.set_index("date_dt")["precip_mm_day"].reindex(days)
        if rain.isna().any():
            raise RuntimeError(f"MSWEP cell ({glat}, {glon}): {int(rain.isna().sum())} missing days")
        after = np.empty(len(rain))
        prev = 0.0
        for i, v in enumerate(rain.to_numpy(float)):
            prev = k * prev + v
            after[i] = prev
        assess = pd.date_range(days.min(), days.max() + pd.Timedelta(days=1), freq="D")
        pre = np.full(len(assess), np.nan)
        pre[1:] = after
        t = pd.DataFrame({"date_dt": assess, "grid_lat": float(glat), "grid_lon": float(glon), "api_pre_event": pre})
        t["warmup_complete"] = np.arange(len(t)) >= cfg.API_WARMUP_DAYS
        t["climatological_doy"] = [c.climatological_doy(str(v.date())) for v in t["date_dt"]]
        ref = t["warmup_complete"] & t["date_dt"].between(study_start, study_end) & t["api_pre_event"].notna()
        ra, rd = t.loc[ref, "api_pre_event"].to_numpy(float), t.loc[ref, "climatological_doy"].to_numpy(int)
        clim, nref = np.full(366, np.nan), np.zeros(366, int)
        for doy in range(1, 366):
            off = ((rd - doy + 182) % 365) - 182
            use = (off >= -cfg.WINDOW_BEFORE) & (off <= cfg.WINDOW_AFTER)
            nref[doy] = int(use.sum())
            if nref[doy] >= cfg.MIN_API_REFERENCE:
                clim[doy] = float(ra[use].mean())
        dd = t["climatological_doy"].to_numpy(int)
        t["api_reference_n"], t["api_climatology"] = nref[dd], clim[dd]
        t["api_anomaly"] = t["api_pre_event"] - t["api_climatology"]
        t.loc[~t["warmup_complete"], "api_anomaly"] = np.nan
        t["date"] = t["date_dt"].dt.strftime("%Y%m%d")
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def pixel_lookup(template, grid: pd.DataFrame) -> pd.DataFrame:
    """Nearest MSWEP cell centre for every pixel of the analysis grid."""
    with rasterio.open(template) as r:
        rows_, cols_, tr, crs = r.height, r.width, r.transform, r.crs
    x = tr.c + (np.arange(cols_) + 0.5) * tr.a
    y = tr.f + (np.arange(rows_) + 0.5) * tr.e
    xx, yy = np.meshgrid(x, y)
    gx, gy = transform("EPSG:4326", crs, grid["grid_lon"].tolist(), grid["grid_lat"].tolist())
    nearest = np.argmin(np.stack([(xx - a) ** 2 + (yy - b) ** 2 for a, b in zip(gx, gy)]), axis=0).ravel()
    ri, ci = np.indices((rows_, cols_))
    return pd.DataFrame({"pixel_id": np.arange(rows_ * cols_), "row": ri.ravel(), "column": ci.ravel(),
                         "x": xx.ravel(), "y": yy.ravel(), "grid_lat": grid["grid_lat"].to_numpy()[nearest],
                         "grid_lon": grid["grid_lon"].to_numpy()[nearest]})


def run_site(info: cfg.SiteInfo) -> None:
    zf = c.discover(c.z_dir(info))
    dates = sorted(set(zf) & set(c.hillshade_dates(info)))
    if not dates:
        raise RuntimeError(f"{info.name}: no z / hillshade dates (run steps 2-3)")
    print(f"\n=== {info.name}: {len(dates)} HLS dates")
    daily = load_daily(mswep_daily(info, dates))
    api = build_api_table(daily, pd.to_datetime(dates[0]), pd.to_datetime(dates[-1]))
    out = c.api_dir(info)
    out.mkdir(parents=True, exist_ok=True)
    api.to_csv(out / f"{info.prefix}_API_daily_climatology.csv", index=False)
    api[api["date"].isin(dates)].to_csv(out / f"{info.prefix}_HLS_API_condition.csv", index=False)
    grid = daily[["grid_lat", "grid_lon"]].drop_duplicates().sort_values(["grid_lat", "grid_lon"]).reset_index(drop=True)
    pixel_lookup(zf[dates[0]], grid).to_csv(out / f"{info.prefix}_pixel_MSWEP_grid_lookup.csv", index=False)
    print(f"  API written: {out}")


def main() -> None:
    for info in cfg.sites_from_args(sys.argv[1:]):
        run_site(info)


if __name__ == "__main__":
    main()
