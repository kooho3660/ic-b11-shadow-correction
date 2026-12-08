"""Step 9b: evaluation of the correction on reservoir shores (Section II-E, Tables III, IV, S7, S11, S16, Fig. 1d).

Inputs per reservoir (step 9a): B11 with the water surface kept and the Fmask water flag (mountain scene rules), the IC
stack of the analyzed dates (dates passing the angle check), DEM on the B11 grid, GSW maximum extent, LiDAR minimum
and maximum per 30 m pixel, daily water levels; the coefficients of step 6.

z exactly as step 3, with the Fmask non-water observations ("reference observations") as the mountain B11:
  dates with a median B11 > SCENE_MAX_B11 over the non-water pixels are removed; z = (B11 - mean) / SD of the
  pixel's other reference observations in the day-of-year window (-15..+14 days, >= 5, SD >= 1e-6), so that z also
  exists on dates when the pixel is water; dates with a median z > HAZE_SHADE_Z over shaded (IC < 0.2) reference
  pixels of the whole grid (>= HAZE_MIN_PIXELS) are removed and z recomputed; |z| beyond the 99.9 % prediction
  interval is set to no data for reference observations only (water itself has large negative z).
  dIC = IC - window mean IC of the same reference observations; z_c = z - D with the model of step 6 (common.correct).
Reference on a gauged date with level h (LiDAR bed terrain): water if the pixel's LiDAR maximum < h, land if its
minimum > h, otherwise mixed (not used). Evaluation domain: pixels within RESERVOIR_DOMAIN_M (100 m) of the GSW body
connected to the reservoir surface, with LiDAR, and above the lowest gauged level of the analyzed dates.
Never-inundated land: LiDAR minimum above the highest gauged level; its Fmask-water observations are left out of the
evaluation (as on the mountain sites). Drawdown zone: domain pixels with LiDAR maximum below the highest level.
Threshold: water if z < T; T = CSI maximum of the uncorrected z over the domain and all analyzed dates (0.05 grid).
Reservoir-tuned threshold T_shade0: CSI maximum of the uncorrected z over the IC = 0 pixels of the domain, used on
IC = 0 pixels only; not determined where the domain holds <= 100 IC = 0 reference-water pixel-dates.
Winter: November-February.

Outputs (RESULT_DIR/step9_reservoirs; per_reservoir/ holds the per-reservoir intermediates the tables are built from):
  TableIII_reservoir_false_water.csv  winter false water (z < T) on never-inundated land at IC = 0, IC < 0.35 and
                                      IC >= 0.35, before and after correction, per reservoir and all ten
  TableIV_reservoir_accuracy.csv      winter CSI, NSE and mean absolute area error per scene at the reservoirs that
                                      meet the criterion (all dates, uncorrected z: NSE > 0.5 and CSI >= 0.5)
  TableS7_reservoir_accuracy.csv      the same for all reservoirs, winter and all dates, and the criterion
  TableS16_reservoir_B11_thresholds.csv  fixed B11 thresholds 0.05 / 0.07 / 0.09 on all reference water and land of
                                      the domain, IC >= 0.5, IC > 0 and IC = 0, before and after (B11c = B11 - SD D)
  TableS11_landcover_reservoirs.csv   land cover of the shade zone (sub-command landcover, Earth Engine)
  reservoir_false_water_all.csv       false-water rates (IC = 0, IC < 0.35, IC >= 0.35, pixels with IC = 0 on
                                      >= 10 % and >= 20 % of the dates) and the cost (drawdown-zone shaded water
                                      missed), winter and all dates, before / after / tuned
  reservoir_thresholds.csv            T, T_shade0, IC = 0 reference-water pixel-dates and winter IC = 0 false water
                                      with T_shade0 (pooled over the reservoirs where it is determined)
  Fig1d_reservoir_water_B11_hist.csv  B11 of reference water within 300 m of the GSW body (all and drawdown zone)
  per_reservoir/<reservoir>_shade_zone.npz   S11 pixels: IC = 0 on >= 10 % of the winter observations (shade),
                                      never-inundated land of the domain (never_dom)
Run:  python step9b_reservoir_evaluation.py [reservoir ...]   (default: all of config.RESERVOIRS; tables from every
                                                               reservoir evaluated so far)
      python step9b_reservoir_evaluation.py tables              (tables only)
      python step9b_reservoir_evaluation.py landcover           (Table S11, needs earthengine-api)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
from scipy import ndimage, stats

import common as c
import config as cfg

GRID = np.arange(-6, 2.0001, 0.05)                 # candidate thresholds T (z)
SHADE_CUT = 0.35                                   # shade: IC < 0.35
FREQ_CUTS = (0.10, 0.20)                           # frequently shaded: IC = 0 on >= 10 % (20 %) of the dates
WINTER = (11, 12, 1, 2)
MIN_IC0_WATER = 100                                # T_shade0 needs > 100 IC = 0 reference-water pixel-dates
SHADE_ZONE_FREQ = 0.10                             # S11 shade zone: IC = 0 on >= 10 % of the winter observations
B11_THRESHOLDS = (0.05, 0.07, 0.09)                # Table S16
S16_GROUPS = ("IC>=0.5", "IC>0", "IC=0")
HIST_EDGES = np.round(np.arange(-0.05, 0.40 + 0.0025 / 2, 0.0025), 4)   # Fig. 1d B11 bins
PIX_KM2 = (cfg.SCALE_M / 1000.0) ** 2
METHODS = ("before", "after", "tuned")             # z with T; z_c with T; z with T_shade0 on IC = 0 pixels


def out_dir(*parts: str) -> Path:
    return cfg.result_dir("step9_reservoirs", *parts)


def ic_file(name: str) -> Path:
    return cfg.DATA_DIR / name / "water_validation_inputs" / "ic_stack.npz"


def dated(folder, pattern) -> dict:
    return {m.group(1): p for p in folder.glob("*.tif") if (m := re.search(pattern, p.name))}


class Grid:
    """Reads any raster on the grid of the first B11 file (rasters projected to that grid may carry extra cells)."""

    def __init__(self, template):
        with rasterio.open(template) as t:
            self.bounds, self.shape = t.bounds, (t.height, t.width)
            self.transform, self.crs = t.transform, t.crs

    def read(self, path) -> np.ndarray:
        with rasterio.open(path) as src:
            w = from_bounds(*self.bounds, transform=src.transform).round_offsets().round_lengths()
            a = src.read(1, window=w, boundless=True, fill_value=np.nan if src.dtypes[0].startswith("float") else
                         (src.nodata if src.nodata is not None else 0), out_shape=self.shape).astype(np.float64)
            if src.nodata is not None:
                a[a == src.nodata] = np.nan
        a[(a == cfg.NODATA) | ~np.isfinite(a)] = np.nan       # Earth Engine fill value
        return a


def loo_stats(b, ic, ref, dates):
    """Leave-one-out window mean / SD of B11 over the reference observations, z, and window mean IC."""
    t = len(dates)
    m = c.window_matrix(dates)
    bf, rf, icf = b.reshape(t, -1), ref.reshape(t, -1).astype(np.float64), ic.reshape(t, -1)
    x = np.where(rf > 0, bf, 0.0)
    ri = ((rf > 0) & np.isfinite(icf)).astype(np.float64)
    xi = np.where(ri > 0, icf, 0.0)
    n, s1, s2 = m @ rf - rf, m @ x - x, m @ (x * x) - x * x
    ni, si = m @ ri - ri, m @ xi - xi
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = s1 / n
        sd = np.sqrt(np.clip((s2 - n * mu * mu) / (n - 1), 0, None))
        z = np.where((n >= cfg.MIN_REFERENCE) & (sd >= cfg.MIN_SD), (bf - mu) / sd, np.nan)
        mic = si / ni
    return z.reshape(b.shape), mic.reshape(b.shape)


def loo_sd(b, ref, dates):
    """Leave-one-out window SD of B11 over the reference observations (no data where z has none)."""
    t = len(dates)
    m = c.window_matrix(dates).astype(np.float64)
    rf = ref.reshape(t, -1).astype(np.float64)
    x = np.where(rf > 0, b.reshape(t, -1), 0.0)
    n, s1, s2 = m @ rf - rf, m @ x - x, m @ (x * x) - x * x
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = s1 / n
        sd = np.sqrt(np.clip((s2 - n * mu * mu) / (n - 1), 0, None))
    sd = np.where((n >= cfg.MIN_REFERENCE) & (sd >= cfg.MIN_SD), sd, np.nan)
    return sd.reshape(b.shape).astype(np.float32)


def best_T(hw, hl) -> float:
    """CSI-maximizing T on GRID from histograms (np.searchsorted bins) of water and land z."""
    tp = np.cumsum(hw)[:-1]
    fp = np.cumsum(hl)[:-1]
    fn = hw.sum() - tp
    return float(GRID[int(np.argmax(tp / np.maximum(tp + fp + fn, 1)))])


def zhist(x):
    return np.bincount(np.searchsorted(GRID, x), minlength=len(GRID) + 1)


# ------------------------------------------------------------------ data and z
def load(name: str, coef: dict) -> dict:
    root = cfg.DATA_DIR / name
    inp = root / "water_validation_inputs"
    b11f = dated(root / cfg.RESERVOIR_B11_DIR, rf"{name}_HLSS30_B11_(\d{{8}})\.tif$")
    wf = dated(root / cfg.RESERVOIR_FMASK_DIR, r"_fmaskwater_(\d{8})\.tif$")
    fk = np.load(ic_file(name))
    ds = [str(d) for d in fk["dates"]]                   # analyzed dates: IC exists (angle check passed)
    g = Grid(b11f[ds[0]])
    b = np.stack([g.read(b11f[d]) for d in ds])
    if np.nanpercentile(np.abs(b), 95) > 2:
        b *= 1e-4
    ic = fk["ic"].astype(float)
    w = np.stack([g.read(wf[d]) for d in ds])
    dem, gsw = g.read(inp / "dem_grid.tif"), g.read(inp / "gsw_max_extent.tif")
    lmin, lmax = g.read(inp / "lidar_min.tif"), g.read(inp / "lidar_max.tif")
    bad = (lmin < -100) | (lmax < -100)                  # unflagged no-data at the LiDAR footprint edge
    lmin[bad], lmax[bad] = np.nan, np.nan
    lv = pd.read_csv(root / f"{name.lower()}_level_combined.csv")
    lev = dict(zip(pd.to_datetime(lv.iloc[:, 0]).dt.strftime("%Y%m%d"), lv.iloc[:, 1]))
    # distance to the GSW body connected to the reservoir surface (flattest DEM elevation)
    vals, cnt = np.unique(np.round(dem[np.isfinite(dem)], 1), return_counts=True)
    flat = np.isclose(dem, float(vals[np.argmax(cnt)]), atol=0.05)
    lab, _ = ndimage.label(gsw > 0, structure=np.ones((3, 3)))
    keep = np.unique(lab[(gsw > 0) & flat])
    dist = ndimage.distance_transform_edt(~np.isin(lab, keep[keep > 0])) * cfg.SCALE_M
    low = min(lev[d] for d in ds if d in lev)
    # step 3 screens and z, with the Fmask non-water observations as reference
    scene = np.array([np.nanmedian(np.where(w[k] != 1, b[k], np.nan)) for k in range(len(ds))]) > cfg.SCENE_MAX_B11
    ref = np.isfinite(b) & (w != 1) & ~scene[:, None, None]
    z, _ = loo_stats(b, ic, ref, ds)
    sh = ref & np.isfinite(z) & np.isfinite(ic) & (ic < 0.2)
    med = np.array([np.median(z[k][sh[k]]) if sh[k].sum() >= cfg.HAZE_MIN_PIXELS else -np.inf for k in range(len(ds))])
    haze = med > cfg.HAZE_SHADE_Z
    ref &= ~haze[:, None, None]
    z, mic = loo_stats(b, ic, ref, ds)
    t = len(ds)
    rf = ref.reshape(t, -1).astype(np.float64)
    n = (c.window_matrix(ds) @ rf - rf).reshape(ref.shape)
    nn = np.maximum(n, 2)
    cap = stats.t.ppf(0.5 + cfg.PREDICTION_INTERVAL / 2, nn - 1) * np.sqrt(1 + 1 / nn)
    z = np.where(ref & np.isfinite(z) & (np.abs(z) > cap), np.nan, z)
    zc = c.correct(z, ic, ic - mic, coef)
    used = [k for k, d in enumerate(ds) if d in lev and not (scene[k] or haze[k])]
    print(f"  {name}: {len(ds)} dates with IC, {len(used)} analyzed (scene screen {int(scene.sum())}, haze screen "
          f"{int(haze.sum())}, no level {sum(d not in lev for d in ds)})", flush=True)
    return dict(ds=ds, g=g, z=z, zc=zc, ic=ic, b=b, ref=ref, lmin=lmin, lmax=lmax, lev=lev, dist=dist, low=low,
                used=used)


# ------------------------------------------------------------------ one reservoir
def evaluate(name: str, coef: dict) -> None:
    L = load(name, coef)
    ds, z, zc, ic, b, ref, lmin, lmax, lev, dist, low, used = (L[k] for k in (
        "ds", "z", "zc", "ic", "b", "ref", "lmin", "lmax", "lev", "dist", "low", "used"))
    pr = out_dir("per_reservoir")
    hi = max(lev[d] for d in ds if d in lev)
    never = np.isfinite(lmin) & (lmin > hi)
    dom = (dist <= cfg.RESERVOIR_DOMAIN_M) & np.isfinite(lmax) & np.isfinite(lmin) & (lmin > low)
    band = dom & (lmax < hi)
    winter = {k: int(ds[k][4:6]) in WINTER for k in used}

    # thresholds and IC = 0 frequency
    H = {k: np.zeros(len(GRID) + 1) for k in ("dw", "dl", "w0", "l0")}
    oks = {}
    f0n, f0d = np.zeros(dom.shape), np.zeros(dom.shape)
    for k in used:
        level = lev[ds[k]]
        ok = np.isfinite(z[k]) & np.isfinite(zc[k]) & np.isfinite(ic[k]) & dom
        ok &= ~(never & np.isfinite(b[k]) & ~ref[k])     # Fmask water on never-inundated land: not evaluated
        water, land = ok & (lmax < level), ok & (lmin > level)
        oks[k] = (water, land)
        f0n += ok & (ic[k] == 0)
        f0d += ok
        for key, m in (("dw", water), ("dl", land), ("w0", water & (ic[k] == 0)), ("l0", land & (ic[k] == 0))):
            H[key] += zhist(z[k][m])
    T, T0 = best_T(H["dw"], H["dl"]), best_T(H["w0"], H["l0"])
    n_w0 = int(H["w0"].sum())
    f0 = f0n / np.maximum(f0d, 1)
    freq = {f"f{int(round(100 * q))}": f0 >= q for q in FREQ_CUTS}

    # per-scene counts
    rows = []
    for k in used:
        water, land = oks[k]
        i0, i35 = ic[k] == 0, ic[k] < SHADE_CUT
        xs = {"before": (z[k], T), "after": (zc[k], T), "tuned": (z[k], np.where(i0, T0, T))}
        r = {"reservoir": name, "date": ds[k], "winter": winter[k], "ref_water": int(water.sum())}
        ol = land & never
        groups = {"ic0": i0, "sh": i35, "sun": ~i35, **freq}
        for gl, gm in groups.items():
            r[f"out_{gl}_n"] = int((ol & gm).sum())
        for gl, gm in (("ic0", i0), ("sh", i35)):
            r[f"bw_{gl}_n"] = int((water & band & gm).sum())
        for m, (x, t) in xs.items():
            p = x < t
            r[f"dom_TP_{m}"] = int((p & water).sum())
            r[f"dom_FP_{m}"] = int((p & land).sum())
            r[f"dom_FN_{m}"] = int((~p & water).sum())
            r[f"dom_FPsh_{m}"] = int((p & land & i35).sum())
            for gl, gm in groups.items():
                r[f"out_{gl}_fp_{m}"] = int((p & ol & gm).sum())
            for gl, gm in (("ic0", i0), ("sh", i35)):
                r[f"bw_{gl}_tp_{m}"] = int((p & water & band & gm).sum())
        rows.append(r)
    pd.DataFrame(rows).to_csv(pr / f"{name}_scenes.csv", index=False)
    pd.DataFrame([{"reservoir": name, "T": round(T, 2), "T_shade0_CSImax": round(T0, 2), "ic0_water_pixel_dates": n_w0,
                   "T_shade0_determined": n_w0 > MIN_IC0_WATER, "dates_with_IC": len(ds),
                   "dates_analyzed": len(used)}]).to_csv(pr / f"{name}_thresholds.csv", index=False)
    print(f"  {name}: T {T:.2f}, T_shade0 {T0:.2f} ({n_w0} IC = 0 reference-water pixel-dates)", flush=True)

    # S11 shade zone: IC = 0 on >= 10 % of the winter observations
    n0, nw = np.zeros(dom.shape), np.zeros(dom.shape)
    for k in used:
        if winter[k]:
            o = np.isfinite(ic[k]) & np.isfinite(b[k])
            nw += o
            n0 += o & (ic[k] == 0)
    shade = (nw > 0) & (n0 / np.maximum(nw, 1) >= SHADE_ZONE_FREQ)
    np.savez_compressed(pr / f"{name}_shade_zone.npz", shade=shade, never_dom=dom & never)

    # S16: fixed B11 thresholds, all reference land of the date
    sd = loo_sd(b, ref, ds)
    cnt = {(g, v, t, q): 0 for g in S16_GROUPS for v in ("before", "after") for t in B11_THRESHOLDS
           for q in ("TP", "FP", "FN", "TN")}
    for k in used:
        level = lev[ds[k]]
        bc = b[k] - sd[k] * (z[k] - zc[k])
        ok = np.isfinite(z[k]) & np.isfinite(zc[k]) & np.isfinite(ic[k]) & np.isfinite(b[k]) & np.isfinite(bc) & dom
        ok &= ~(never & np.isfinite(b[k]) & ~ref[k])
        water, land = ok & (lmax < level), ok & (lmin > level)
        for g, gm in (("IC>=0.5", ic[k] >= 0.5), ("IC>0", ic[k] > 0), ("IC=0", ic[k] == 0)):
            w_, l_ = water & gm, land & gm
            for v, x in (("before", b[k]), ("after", bc)):
                for t in B11_THRESHOLDS:
                    wet = x < t
                    cnt[(g, v, t, "TP")] += int((w_ & wet).sum())
                    cnt[(g, v, t, "FN")] += int((w_ & ~wet).sum())
                    cnt[(g, v, t, "FP")] += int((l_ & wet).sum())
                    cnt[(g, v, t, "TN")] += int((l_ & ~wet).sum())
    pd.DataFrame([{"reservoir": name, "group": g, "version": v, "threshold": t, "count": q, "n": n}
                  for (g, v, t, q), n in cnt.items()]).to_csv(pr / f"{name}_S16_counts.csv", index=False)

    # Fig. 1d: B11 of reference water within 300 m of the GSW body
    near = (dist <= cfg.RESERVOIR_BANK_M) & np.isfinite(lmax)
    hist = {"water_all": np.zeros(len(HIST_EDGES) - 1), "water_drawdown": np.zeros(len(HIST_EDGES) - 1)}
    for k in used:
        wm = near & (lmax < lev[ds[k]]) & np.isfinite(b[k])
        if not wm.any():
            continue
        hist["water_all"] += np.histogram(np.clip(b[k][wm], HIST_EDGES[0], HIST_EDGES[-1] - 1e-6), HIST_EDGES)[0]
        wd = wm & (lmin > low)
        hist["water_drawdown"] += np.histogram(np.clip(b[k][wd], HIST_EDGES[0], HIST_EDGES[-1] - 1e-6), HIST_EDGES)[0]
    pd.DataFrame([{"reservoir": name, "group": g, "bin_lo": lo, "count": int(v)} for g, h in hist.items()
                  for lo, v in zip(HIST_EDGES[:-1], h) if v]).to_csv(pr / f"{name}_water_B11_hist.csv", index=False)


# ------------------------------------------------------------------ tables
def rates(x: pd.DataFrame, m: str) -> dict:
    """False water (%) on never-inundated land and the drawdown-zone shaded water missed, method m."""
    nsc = len(x)
    r = {f"rate_{gl}_%": 100 * x[f"out_{gl}_fp_{m}"].sum() / x[f"out_{gl}_n"].sum()
         for gl in ("ic0", "sh", "sun", "f10", "f20")}
    for gl in ("ic0", "sh"):
        n, tp = x[f"bw_{gl}_n"].sum(), x[f"bw_{gl}_tp_{m}"].sum()
        r[f"drawdown_{gl}_water_recall_%"] = 100 * tp / max(n, 1)
        r[f"drawdown_{gl}_water_missed_km2_per_scene"] = (n - tp) * PIX_KM2 / nsc
    return r


def method1(x: pd.DataFrame, m: str) -> dict:
    """Water-area accuracy over the domain: CSI over all pixel-dates, NSE and mean absolute error of the area."""
    tp, fp, fn = x[f"dom_TP_{m}"], x[f"dom_FP_{m}"], x[f"dom_FN_{m}"]
    ref = (tp + fn) * PIX_KM2
    err = (fp - fn) * PIX_KM2
    return {"scenes": len(x), "CSI": tp.sum() / (tp.sum() + fp.sum() + fn.sum()),
            "NSE": 1 - (err ** 2).sum() / ((ref - ref.mean()) ** 2).sum(), "abs_err_km2": err.abs().mean()}


def tables() -> None:
    out, pr = out_dir(), out_dir("per_reservoir")
    names = sorted(n for n in cfg.RESERVOIRS if (pr / f"{n}_scenes.csv").exists())
    d = pd.concat([pd.read_csv(pr / f"{n}_scenes.csv", dtype={"date": str}) for n in names])
    th = pd.concat([pd.read_csv(pr / f"{n}_thresholds.csv") for n in names]).set_index("reservoir")
    pooled_name = "All ten" if len(names) == 10 else f"All {len(names)}"
    w = d[d.winter]

    # Table III (winter)
    rows = []
    for name, x in [(n, w[w.reservoir == n]) for n in names] + [(pooled_name, w)]:
        r = {"Reservoir": name, "IC = 0 pixel-dates": int(x.out_ic0_n.sum()),
             "Classified as water, IC = 0, before": int(x.out_ic0_fp_before.sum()),
             "Classified as water, IC = 0, after": int(x.out_ic0_fp_after.sum())}
        for g in ("ic0", "sh", "sun"):
            for m in ("before", "after"):
                r[f"rate_{g}_{m}_%"] = 100 * x[f"out_{g}_fp_{m}"].sum() / x[f"out_{g}_n"].sum()
        r["IC < 0.35 pixel-dates"] = int(x.out_sh_n.sum())
        rows.append(r)
    pd.DataFrame(rows).round(3).to_csv(out / "TableIII_reservoir_false_water.csv", index=False, encoding="utf-8-sig")

    # false water and cost, winter and all dates
    rows = []
    for name, x0 in [(n, d[d.reservoir == n]) for n in names] + [(pooled_name, d)]:
        for se in ("all", "winter"):
            x = x0 if se == "all" else x0[x0.winter]
            for m in METHODS:
                rows.append({"reservoir": name, "dates": se, "method": m, "scenes": len(x), **rates(x, m)})
    pd.DataFrame(rows).to_csv(out / "reservoir_false_water_all.csv", index=False)

    # Tables S7 and IV (method 1)
    rows = []
    for n in names:
        x = d[d.reservoir == n]
        v = {(se, m): method1(x if se == "all" else x[x.winter], m) for se in ("winter", "all") for m in ("before", "after")}
        met = bool(v[("all", "before")]["NSE"] > 0.5 and v[("all", "before")]["CSI"] >= 0.5)
        rows.append({"Reservoir": n, "Criterion met": met, "Scenes, winter": v[("winter", "before")]["scenes"],
                     **{f"{k} {se} {m}": v[(se, m)][k] for se in ("winter", "all") for m in ("before", "after")
                        for k in ("CSI", "NSE", "abs_err_km2")}})
    s7 = pd.DataFrame(rows)
    s7.drop(columns="Scenes, winter").round(4).to_csv(out / "TableS7_reservoir_accuracy.csv", index=False,
                                                      encoding="utf-8-sig")
    t4 = s7[s7["Criterion met"]]
    pd.DataFrame({"Reservoir": t4.Reservoir, "Scenes": t4["Scenes, winter"],
                  "CSI before": t4["CSI winter before"], "CSI after": t4["CSI winter after"],
                  "NSE before": t4["NSE winter before"], "NSE after": t4["NSE winter after"],
                  "MAE before (km2)": t4["abs_err_km2 winter before"],
                  "MAE after (km2)": t4["abs_err_km2 winter after"]}).round(4).to_csv(
        out / "TableIV_reservoir_accuracy.csv", index=False, encoding="utf-8-sig")

    # thresholds and the reservoir-tuned threshold
    rows = []
    for n in names:
        x = w[w.reservoir == n]
        det = bool(th.loc[n, "T_shade0_determined"])
        rows.append({"reservoir": n, "T": th.loc[n, "T"], "T_shade0": th.loc[n, "T_shade0_CSImax"] if det else np.nan,
                     "ic0_water_pixel_dates": int(th.loc[n, "ic0_water_pixel_dates"]), "T_shade0_determined": det,
                     **{f"winter_rate_ic0_{m}_%": 100 * x[f"out_ic0_fp_{m}"].sum() / x.out_ic0_n.sum()
                        for m in (METHODS if det else ("before", "after"))}})
    ok = [r["reservoir"] for r in rows if r["T_shade0_determined"]]
    x = w[w.reservoir.isin(ok)]
    rows.append({"reservoir": "Pooled, T_shade0 determined (" + ", ".join(ok) + ")",
                 **{f"winter_rate_ic0_{m}_%": 100 * x[f"out_ic0_fp_{m}"].sum() / x.out_ic0_n.sum() for m in METHODS}})
    pd.DataFrame(rows).to_csv(out / "reservoir_thresholds.csv", index=False)

    # Table S16 (pooled, all reference land)
    s16 = [pr / f"{n}_S16_counts.csv" for n in names if (pr / f"{n}_S16_counts.csv").exists()]
    if s16:
        c16 = pd.concat([pd.read_csv(p) for p in s16])
        t = c16.groupby(["group", "version", "threshold", "count"], as_index=False).n.sum()
        t = t.pivot_table(index=["group", "version", "threshold"], columns="count", values="n").reset_index()
        t[["FN", "FP", "TN", "TP"]] = t[["FN", "FP", "TN", "TP"]].astype(np.int64)
        t["false_water_%"] = (100 * t.FP / (t.FP + t.TN)).round(2)
        t["missed_water_%"] = (100 * t.FN / (t.TP + t.FN)).round(2)
        t[["group", "version", "threshold", "FN", "FP", "TN", "TP", "false_water_%", "missed_water_%"]].to_csv(
            out / "TableS16_reservoir_B11_thresholds.csv", index=False)
    # Fig. 1d
    hf = [pr / f"{n}_water_B11_hist.csv" for n in names if (pr / f"{n}_water_B11_hist.csv").exists()]
    if hf:
        pd.concat([pd.read_csv(p) for p in hf]).to_csv(out / "Fig1d_reservoir_water_B11_hist.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(pd.read_csv(out / "TableIII_reservoir_false_water.csv").round(2).to_string(index=False))
        print(pd.read_csv(out / "TableS7_reservoir_accuracy.csv").to_string(index=False))
        print(pd.read_csv(out / "reservoir_thresholds.csv").round(2).to_string(index=False))
    print(f"  saved {out}", flush=True)


# ------------------------------------------------------------------ Table S11 land cover (Earth Engine)
WORLDCOVER = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built", 60: "bare", 80: "water", 90: "wetland"}


def landcover_layers():
    """Forest as the mountain sites (JAXA PALSAR-2 FNF share >= 0.8, Meta canopy cover (>= 5 m) >= 0.7, mean canopy
    height >= 5 m) and the share of each ESA WorldCover v200 class in the 30 m cell."""
    import ee
    fnf = ee.ImageCollection("JAXA/ALOS/PALSAR/YEARLY/FNF4").select("fnf")
    forest_all = fnf.map(lambda im: im.lte(2).And(im.gte(1))).min()
    fnf_frac = (forest_all.setDefaultProjection(fnf.first().projection()).unmask(0).toFloat()
                .reduceResolution(ee.Reducer.mean(), maxPixels=64).rename("fnf_fraction"))
    ch = ee.ImageCollection("projects/meta-forest-monitoring-okw37/assets/CanopyHeight")
    hgt = ch.mosaic().setDefaultProjection(ch.first().projection()).toFloat()
    cover = hgt.gte(5).toFloat().reduceResolution(ee.Reducer.mean(), maxPixels=4096).rename("canopy_cover")
    height = hgt.reduceResolution(ee.Reducer.mean(), maxPixels=4096).rename("canopy_height")
    wc = ee.ImageCollection("ESA/WorldCover/v200").first()
    shares = [wc.eq(k).toFloat().setDefaultProjection(wc.projection())
              .reduceResolution(ee.Reducer.mean(), maxPixels=64).rename(f"wc_{v}") for k, v in WORLDCOVER.items()]
    return ee.Image.cat([fnf_frac, cover, height] + shares)


def landcover_on_grid(image, g: Grid) -> dict:
    import ee
    h, w = g.shape
    n = max(4, int(np.ceil(max(h, w) / 150)))      # <= ~150 x 150 cells per call (1 m canopy reprojection limit)
    xs, ys = np.linspace(0, w, n + 1).astype(int), np.linspace(0, h, n + 1).astype(int)
    bands = image.bandNames().getInfo()
    out = {b: np.full(g.shape, np.nan) for b in bands}
    t = g.transform
    for j in range(n):
        for i in range(n):
            sub = {"dimensions": {"width": int(xs[i + 1] - xs[i]), "height": int(ys[j + 1] - ys[j])},
                   "affineTransform": {"scaleX": t.a, "shearX": 0, "translateX": t.c + xs[i] * t.a, "shearY": 0,
                                       "scaleY": t.e, "translateY": t.f + ys[j] * t.e},
                   "crsCode": g.crs.to_string()}
            raw = ee.data.computePixels({"expression": image.toFloat().unmask(-9999, False),
                                         "fileFormat": "NUMPY_NDARRAY", "grid": sub})
            for b in bands:
                v = np.asarray(raw[b], dtype=np.float64)
                v[v == -9999] = np.nan
                out[b][ys[j]:ys[j + 1], xs[i]:xs[i + 1]] = v
    return out


def landcover() -> None:
    import ee
    ee.Initialize(project=cfg.GEE_PROJECT)
    img = landcover_layers()
    pr = out_dir("per_reservoir")
    rows = []
    for n in cfg.RESERVOIRS:
        f = pr / f"{n}_shade_zone.npz"
        if not f.exists():
            continue
        s = np.load(f)
        b11f = dated(cfg.DATA_DIR / n / cfg.RESERVOIR_B11_DIR, rf"{n}_HLSS30_B11_(\d{{8}})\.tif$")
        g = Grid(b11f[sorted(b11f)[0]])
        assert s["shade"].shape == g.shape, (s["shade"].shape, g.shape)
        a = landcover_on_grid(img, g)
        forest = (a["fnf_fraction"] >= 0.8) & (a["canopy_cover"] >= 0.7) & (a["canopy_height"] >= 5)
        wc = np.stack([a[f"wc_{v}"] for v in WORLDCOVER.values()])
        major = np.array(list(WORLDCOVER.values()))[np.nanargmax(np.nan_to_num(wc, nan=-1), axis=0)]
        for label, m in (("shaded_never_land", s["shade"] & s["never_dom"]), ("all_never_land", s["never_dom"])):
            r = {"site": n, "pixels": label, "n": int(m.sum()), "forest_%": 100 * forest[m].mean(),
                 "canopy_cover_mean": np.nanmean(a["canopy_cover"][m]),
                 "canopy_height_mean_m": np.nanmean(a["canopy_height"][m])}
            r |= {f"WC_{v}_%": 100 * np.mean(major[m] == v) for v in WORLDCOVER.values()}
            rows.append(r)
        print(f"  {n}: shade zone {rows[-2]['n']} px, forest {rows[-2]['forest_%']:.0f} %, "
              f"WorldCover tree {rows[-2]['WC_tree_%']:.0f} %", flush=True)
    t = pd.DataFrame(rows)
    tot = []
    for label, x in t.groupby("pixels", sort=False):
        wt = x.n / x.n.sum()
        tot.append({"site": "Pooled", "pixels": label, "n": int(x.n.sum()),
                    **{k: float((x[k] * wt).sum()) for k in t.columns
                       if k.endswith("%") or k.endswith("mean") or k.endswith("_m")}})
    t = pd.concat([t, pd.DataFrame(tot)], ignore_index=True)
    t.to_csv(out_dir() / "TableS11_landcover_reservoirs.csv", index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.1f}".format):
        print(t.to_string(index=False))


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if args[:1] == ["landcover"]:
        landcover()
        return
    if args[:1] != ["tables"]:
        coef = c.read_coefficients()
        for n in args or list(cfg.RESERVOIRS):
            evaluate(n, coef)
    tables()


if __name__ == "__main__":
    main()
