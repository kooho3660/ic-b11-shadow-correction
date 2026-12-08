"""Step 5: bin means of z over IC at the development sites (Fig. 3 c, d) and the example pixel of Fig. 3 a, b.

  IC bins: IC = 0 alone, then (0, 0.05], (0.05, 0.10], ..., (0.95, 1.0]
  bin mean z with the 95 % acquisition-date block-bootstrap CI (2,000 replicates), pixel-date count and
  z percentiles (10, 25, 50, 75, 90), per site and pooled
  pooled (IC, z) histogram for the column-normalized density p(z | IC) of Fig. 3c
  example pixel of Fig. 3 a, b (Mudeungsan): climatology defined on the most days of year at the site, mean IC
  0.5-0.8, |z| <= 3, B11 < 0.35, the most valid z among these

Outputs: RESULT_DIR/step5_IC_bins/<site>_IC_bin_means.csv, Pooled_IC_bin_means.csv, Pooled_IC_z_histogram.csv,
         Mudeungsan_example_pixel_timeseries.csv
Run:  python step5_IC_bins.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import common as c
import config as cfg

EXAMPLE_SITE = cfg.EXAMPLE_SITE


def bin_index(ic):
    return np.where(ic == 0, 0, np.clip(np.searchsorted(cfg.IC_UPPER, ic, side="left") + 1, 1, len(cfg.IC_UPPER)))


def bin_means(ic, z, date, rng):
    """Bin mean z with the date-block bootstrap CI; dates are resampled with replacement."""
    nb = len(cfg.IC_UPPER) + 1
    b = bin_index(ic)
    dates, did = np.unique(date, return_inverse=True)
    n_t = len(dates)
    key = did * nb + b
    s = np.bincount(key, z, n_t * nb).reshape(n_t, nb)
    n = np.bincount(key, minlength=n_t * nb).reshape(n_t, nb).astype(float)
    boots = np.empty((cfg.N_BOOT, nb))
    for i in range(cfg.N_BOOT):
        w = np.bincount(rng.integers(0, n_t, n_t), minlength=n_t).astype(float)
        boots[i] = (w @ s) / np.maximum(w @ n, 1)
    lo, hi = np.nanquantile(boots, [0.025, 0.975], axis=0)
    t = pd.DataFrame({"lo": np.r_[0.0, 0.0, cfg.IC_UPPER[:-1]], "hi": np.r_[0.0, cfg.IC_UPPER], "n": n.sum(0),
                      "mean_z": s.sum(0) / np.maximum(n.sum(0), 1), "CI95_low": lo, "CI95_high": hi,
                      "dates": (n > 0).sum(0)})
    t["center"] = np.where(t.hi == 0, 0.0, (t.lo + t.hi) / 2)
    for p in (10, 25, 50, 75, 90):
        t[f"z_p{p}"] = [float(np.percentile(z[b == k], p)) if np.any(b == k) else np.nan for k in range(nb)]
    return t


def histogram(ic, z, out):
    """Full-data (IC, z) histogram: IC columns between the 1/255 steps (IC = 0 alone, then 5 steps per column),
    z rows of 0.125."""
    ex = np.r_[-0.5, np.arange(0.5, 255.6, 5)] / 255
    ez = np.arange(-4.0, 4.0001, 0.125)
    h, _, _ = np.histogram2d(ic.astype(np.float64), z.astype(np.float64), bins=[ex, ez])
    col_n = np.bincount(np.clip(np.searchsorted(ex, ic, side="right") - 1, 0, len(ex) - 2), minlength=len(ex) - 1)
    ii, jj = np.meshgrid(np.arange(len(ex) - 1), np.arange(len(ez) - 1), indexing="ij")
    pd.DataFrame({"IC_lo": ex[ii.ravel()], "IC_hi": ex[ii.ravel() + 1], "z_lo": ez[jj.ravel()],
                  "z_hi": ez[jj.ravel() + 1], "count": h.ravel().astype(np.int64),
                  "column_n": col_n[ii.ravel()]}).to_csv(out / "Pooled_IC_z_histogram.csv", index=False)


def example_pixel(st, out):
    dates = st["dates"]
    doy = np.array([c.climatological_doy(x) for x in dates])
    d = np.arange(1, 366)
    off = ((doy[None, :] - d[:, None] + 182) % 365) - 182
    w = ((off >= -cfg.WINDOW_BEFORE) & (off <= cfg.WINDOW_AFTER)).astype(np.float32)
    covered = ((w @ st["b11_valid"].astype(np.float32)) >= cfg.MIN_REFERENCE).sum(0)
    use, ic, b11, z = st["use"], st["ic"], st["b11"], st["z"]
    with np.errstate(invalid="ignore"):
        ic_all = np.nanmean(np.where(use, ic, np.nan), axis=0)
        zmax = np.nanmax(np.where(use, np.abs(z), np.nan), axis=0)
        bmax = np.nanmax(np.where(st["b11_valid"], b11, np.nan), axis=0)
    ok = (covered == covered.max()) & (ic_all > 0.5) & (ic_all < 0.8) & (zmax <= 3) & (bmax < 0.35)
    q = int(np.argmax(np.where(ok, use.sum(0), -1)))      # automatic choice (criteria above)
    if cfg.EXAMPLE_PIXEL is not None:                      # the pixel shown in the paper
        q = int(cfg.EXAMPLE_PIXEL)
    t = pd.DataFrame({"date": dates, "doy": doy, "IC": ic[:, q], "B11": b11[:, q], "z": z[:, q], "use": use[:, q],
                      "pixel": q})
    t[t.use].drop(columns="use").to_csv(out / f"{EXAMPLE_SITE}_example_pixel_timeseries.csv", index=False)
    print(f"  example pixel {q}: mean IC {ic_all[q]:.2f}, {int(use[:, q].sum())} valid z")


def main() -> None:
    out = cfg.result_dir("step5_IC_bins")
    rng = np.random.default_rng(cfg.SEED)
    pooled = {k: [] for k in ("z", "ic", "date")}
    for info in cfg.SITES:
        st = c.load_stacks(info, with_b11=info.name == EXAMPLE_SITE)
        if info.name == EXAMPLE_SITE:
            example_pixel(st, out)
        d = c.flat(st, "z", "ic")
        t = bin_means(d["ic"], d["z"], d["date"], rng)
        t.to_csv(out / f"{info.name}_IC_bin_means.csv", index=False)
        print(f"  {info.name}: {len(d['z']):,} pixel-dates, mean z at IC = 0 {t.mean_z.iloc[0]:+.3f}")
        for k in pooled:
            pooled[k].append(d[k])
        del st, d
    p = {k: np.concatenate(v) for k, v in pooled.items()}
    t = bin_means(p["ic"], p["z"], p["date"], rng)
    t.to_csv(out / "Pooled_IC_bin_means.csv", index=False)
    histogram(p["ic"], p["z"], out)
    print(f"  Pooled: {len(p['z']):,} pixel-dates, mean z at IC = 0 {t.mean_z.iloc[0]:+.3f}\n  saved {out}")


if __name__ == "__main__":
    main()
