"""Shared helpers (steps 3-7).

Definitions
  z     standardized B11 anomaly: (B11 - window mean) / window SD; window = same pixel, all years, circular
        day-of-year window -15..+14 around the date with the target left out, >= 5 other observations, SD with
        ddof = 1; two date screens and a 99.9 % prediction-interval cap (step 3)
  IC    ArcGIS hillshade with shadows / 255 (step 2)
  dIC   IC - mean IC of the other observations in the same window (valid B11 and IC, screened dates removed)
  API'  antecedent precipitation index anomaly (MSWEP, K = 0.95, step 4), per 10 mm in the model
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

import config as cfg

DATE_PATTERN = re.compile(r"(20\d{6})")


# ------------------------------------------------------------------ raster I/O
def read_raster(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        values = src.read(1).astype(np.float64)
        if src.nodata is not None:
            values[values == src.nodata] = np.nan
    return values


def read_b11(path: Path) -> np.ndarray:
    a = read_raster(path)
    if np.isfinite(a).any() and np.nanpercentile(np.abs(a), 95) > 2:   # scaled integers -> reflectance
        a *= 1e-4
    return a


def write_like(path: Path, values: np.ndarray, template: Path) -> None:
    with rasterio.open(template) as src:
        profile = src.profile | {"dtype": "float32", "nodata": cfg.NODATA, "compress": "lzw", "count": 1}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.where(np.isfinite(values), values, cfg.NODATA).astype(np.float32), 1)


def discover(folder: Path) -> dict[str, Path]:
    found = {}
    for path in sorted(folder.glob("*.tif")):
        m = DATE_PATTERN.search(path.stem)
        if m:
            found[m.group(1)] = path
    return found


def z_dir(info: cfg.SiteInfo) -> Path:
    return info.folder / "B11_standardized_anomaly" / "z_anomaly_loo"


def screened_path(info: cfg.SiteInfo) -> Path:
    return z_dir(info) / f"{info.prefix}_screened_dates.csv"


def api_dir(info: cfg.SiteInfo) -> Path:
    return info.folder / "API_illumination_scatter"


# ------------------------------------------------------------------ day-of-year window
def climatological_doy(date: str) -> int:
    ts = pd.Timestamp(date)
    day = 28 if (ts.month == 2 and ts.day == 29) else ts.day
    return int(pd.Timestamp(2001, ts.month, day).dayofyear)


def window_matrix(dates: list[str]) -> np.ndarray:
    """m[t, s] = 1 if date s lies in the window of target date t."""
    doys = np.array([climatological_doy(d) for d in dates])
    off = ((doys[None, :] - doys[:, None] + 182) % 365) - 182
    return ((off >= -cfg.WINDOW_BEFORE) & (off <= cfg.WINDOW_AFTER)).astype(np.float64)


def window_stats(m: np.ndarray, x: np.ndarray, valid: np.ndarray):
    """Window mean, sample SD (ddof = 1) and count for every target date (x: dates x pixels)."""
    v = valid.astype(np.float64)
    xv = np.where(valid, x, 0.0)
    n = m @ v
    s1, s2 = m @ xv, m @ (xv * xv)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / n
        var = (s2 - n * mean * mean) / (n - 1)
    return mean, np.sqrt(np.clip(var, 0, None)), n


# ------------------------------------------------------------------ stacks
def hillshade_dates(info: cfg.SiteInfo) -> list[str]:
    return sorted(discover(info.folder / "hillshade"))


def load_stacks(info: cfg.SiteInfo, with_b11: bool = False) -> dict:
    """Per-date stacks (dates x pixels) of z, IC and dIC, and the analysed pixel-dates ("use")."""
    dates = hillshade_dates(info)
    zf = discover(z_dir(info))
    b11 = np.stack([read_b11(info.folder / f"{info.prefix}_HLSS30_B11_{d}.tif").ravel() for d in dates])
    ic = np.stack([read_raster(info.folder / "hillshade" / f"{info.prefix}_hillshade_{d}.tif").ravel()
                   for d in dates]) / 255.0
    z = np.stack([read_raster(zf[d]).ravel() if d in zf else np.full(b11.shape[1], np.nan) for d in dates])
    m = window_matrix(dates) - np.eye(len(dates))          # leave the target date out
    screened = set(pd.read_csv(screened_path(info), dtype={"date": str}).date) if screened_path(info).exists() else set()
    kept = np.array([d not in screened for d in dates])[:, None]
    valid_ic = np.isfinite(b11) & np.isfinite(ic) & kept
    mean_ic, _, _ = window_stats(m, ic, valid_ic)
    with rasterio.open(info.folder / f"{info.prefix}_CopernicusGLO30_DEM.tif") as src:
        shape = (src.height, src.width)
    dic = ic - mean_ic
    out = {"dates": dates, "z": z, "ic": ic, "dic": dic, "use": np.isfinite(z) & valid_ic & np.isfinite(dic),
           "b11_valid": np.isfinite(b11), "shape": shape}
    if with_b11:
        out["b11"] = b11
    return out


def api_stack(info: cfg.SiteInfo, dates: list[str]) -> np.ndarray:
    """API anomaly (mm) of each pixel's nearest MSWEP cell on every date (dates x pixels)."""
    d = api_dir(info)
    api = pd.read_csv(d / f"{info.prefix}_HLS_API_condition.csv", dtype={"date": str})
    api["date"] = api["date"].str.zfill(8)
    api = api.dropna(subset=["api_anomaly"])
    key = lambda lat, lon: (round(float(lat), 6), round(float(lon), 6))
    lookup = {(r.date, key(r.grid_lat, r.grid_lon)): float(r.api_anomaly) for r in api.itertuples(index=False)}
    pixels = pd.read_csv(d / f"{info.prefix}_pixel_MSWEP_grid_lookup.csv",
                         usecols=["pixel_id", "grid_lat", "grid_lon"]).sort_values("pixel_id")
    keys = [key(a, b) for a, b in zip(pixels.grid_lat, pixels.grid_lon)]
    grid_keys = sorted(set(keys))
    gid = np.asarray([grid_keys.index(k) for k in keys])
    out = np.full((len(dates), len(keys)), np.nan)
    for t, date in enumerate(dates):
        out[t] = np.array([lookup.get((date, k), np.nan) for k in grid_keys])[gid]
    return out


def flat(st: dict, *keys: str) -> dict:
    """Analysed pixel-dates as 1-D arrays (plus the date of each)."""
    use = st["use"]
    t_idx = np.broadcast_to(np.arange(len(st["dates"]))[:, None], use.shape)[use]
    out = {k: st[k][use].astype(np.float32) for k in keys}
    out["date"] = np.array(st["dates"])[t_idx]
    return out


# ------------------------------------------------------------------ bins (steps 5, 8)
def ic_bin_index(ic):
    """0 = IC exactly 0; k = (IC_UPPER[k-2], IC_UPPER[k-1]] for k >= 1 (0.05 wide)."""
    return np.where(ic == 0, 0, np.clip(np.searchsorted(cfg.IC_UPPER, ic, side="left") + 1, 1, len(cfg.IC_UPPER)))


def ic_bin_x():
    """Bin position: 0 for IC = 0, the midpoint otherwise."""
    lo = np.r_[0.0, cfg.IC_UPPER[:-1]]
    return np.r_[0.0, (lo + cfg.IC_UPPER) / 2]


def dic_bin_index(dic):
    e = cfg.DIC_EDGES
    return np.clip(np.searchsorted(e, dic, side="left") - 1, 0, len(e) - 2)


def dic_bin_x():
    """Bin position: the midpoint, 0.005 beyond the edge for the two open-ended bins."""
    a, b = cfg.DIC_EDGES[:-1], cfg.DIC_EDGES[1:]
    with np.errstate(invalid="ignore"):
        x = (a + b) / 2
    x[0], x[-1] = b[0] - 0.005, a[-1] + 0.005
    return x


def dic_inside_clip():
    """dIC bins that lie inside the clip range (the correction is constant beyond it)."""
    a, b = cfg.DIC_EDGES[:-1], cfg.DIC_EDGES[1:]
    return np.isfinite(a) & np.isfinite(b) & (a >= -cfg.CLIP_C - 1e-9) & (b <= cfg.CLIP_C + 1e-9)


# ------------------------------------------------------------------ correction model
TERMS = ["intercept", "IC", "IC_squared", "API_per_10mm", "dIC_clip", "IC0"]


def design(ic, dic, api10):
    return np.column_stack([np.ones_like(ic), ic, ic ** 2, api10, np.clip(dic, -cfg.CLIP_C, cfg.CLIP_C),
                            (ic == 0).astype(np.float64)])


def illumination_term(coef: dict, ic, dic):
    """f(IC, dIC) = b1 IC + b2 IC^2 + b4 clip(dIC) + b5 1[IC = 0]."""
    return (coef["IC"] * ic + coef["IC_squared"] * ic ** 2 + coef["dIC_clip"] * np.clip(dic, -cfg.CLIP_C, cfg.CLIP_C)
            + coef["IC0"] * (np.asarray(ic) == 0))


def correct(z, ic, dic, coef: dict):
    """Corrected anomaly: z - D, D = f(IC, dIC) - f_bar, f_bar the mean of f over the fitted pixel-dates (the API'
    term is kept)."""
    return z - (illumination_term(coef, ic, dic) - coef["f_bar"])


def read_coefficients(path: Path | None = None) -> dict:
    t = pd.read_csv(path or cfg.RESULT_DIR / "step6_correction" / "coefficients.csv")
    return dict(zip(t.term, t.estimate))

