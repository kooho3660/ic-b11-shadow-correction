"""Step 3: pixel-wise standardized B11 anomaly z.

    z_it = (B11_it - mean(B11_i, window)) / SD(B11_i, window)

Window: same pixel, all years, circular day-of-year window from 15 days before to 14 days after the date, with the
observation on the date itself left out; >= 5 other valid observations, sample SD (ddof = 1) >= 1e-6.
Date screens (dates removed from the data, also from the windows of other dates):
  1. scene-median B11 > 0.4 (anomalously bright scene passed by Fmask)
  2. median z of shaded pixels (IC < 0.2, at least 300) > 3 (haze over the shaded slopes), z after screen 1
Outliers: |z| beyond the 99.9 % prediction interval for n reference observations, t(0.9995, n - 1) sqrt(1 + 1/n),
are set to no data. Dates are those with both a B11 raster (step 1) and a hillshade raster (step 2).

Outputs: DATA_DIR/<site>/nowater/B11_standardized_anomaly/z_anomaly_loo/<site>_nowater_B11_z_anomaly_<date>.tif
         and <site>_nowater_screened_dates.csv (date, screen)
Run:  python step3_z_anomaly.py [site ...]
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy import stats

import common as c
import config as cfg


def loo_z(m, b11, valid):
    mean, sd, n = c.window_stats(m, b11, valid)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (b11 - mean) / sd
    ok = valid & (n >= cfg.MIN_REFERENCE) & np.isfinite(sd) & (sd >= cfg.MIN_SD)
    return np.where(ok, z, np.nan), n


def run_site(info: cfg.SiteInfo) -> None:
    out = c.z_dir(info)
    out.mkdir(parents=True, exist_ok=True)
    b11_files = {d: p for d, p in c.discover(info.folder).items() if "_HLSS30_B11_" in p.name}
    dates = sorted(set(b11_files) & set(c.hillshade_dates(info)))
    if len(dates) < 2:
        raise RuntimeError(f"{info.name}: fewer than two B11 / hillshade dates (run step 2 first)")
    b11 = np.stack([c.read_b11(b11_files[d]).ravel() for d in dates])
    ic = np.stack([c.read_raster(info.folder / "hillshade" / f"{info.prefix}_hillshade_{d}.tif").ravel()
                   for d in dates]) / 255.0
    shape = c.read_raster(b11_files[dates[0]]).shape
    print(f"\n=== {info.name}: {len(dates)} dates, grid {shape[0]} x {shape[1]}")
    m = c.window_matrix(dates) - np.eye(len(dates))          # the target date is left out of its own window
    finite = np.isfinite(b11)
    scene = np.nanmedian(np.where(finite, b11, np.nan), 1) > cfg.SCENE_MAX_B11
    z1, _ = loo_z(m, b11, finite & ~scene[:, None])
    shade = np.isfinite(z1) & np.isfinite(ic) & (ic < 0.2)
    med = np.array([np.median(z1[t][shade[t]]) if shade[t].sum() >= cfg.HAZE_MIN_PIXELS else -np.inf
                    for t in range(len(dates))])
    haze = med > cfg.HAZE_SHADE_Z
    del z1, shade
    z, n = loo_z(m, b11, finite & ~(scene | haze)[:, None])
    nn = np.maximum(n, 2)
    cap = stats.t.ppf(0.5 + cfg.PREDICTION_INTERVAL / 2, nn - 1) * np.sqrt(1 + 1 / nn)
    capped = np.isfinite(z) & (np.abs(z) > cap)
    z[capped] = np.nan
    rows = [{"date": d, "screen": "scene median B11 > 0.4"} for d, s in zip(dates, scene) if s]
    rows += [{"date": d, "screen": "shaded median z > 3"} for d, h in zip(dates, haze) if h]
    pd.DataFrame(rows, columns=["date", "screen"]).to_csv(c.screened_path(info), index=False)
    for t, d in enumerate(dates):
        c.write_like(out / f"{info.prefix}_B11_z_anomaly_{d}.tif", z[t].reshape(shape), b11_files[d])
    print(f"  screened dates: {len(rows)}; |z| beyond the prediction interval: "
          f"{100 * capped.sum() / max(np.isfinite(z).sum() + capped.sum(), 1):.2f} % of z values")
    print(f"  z written: {out}")


def main() -> None:
    for info in cfg.sites_from_args(sys.argv[1:]):
        run_site(info)


if __name__ == "__main__":
    main()
