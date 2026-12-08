"""Step 6: fit of the correction model to the three development sites pooled, and its application.

    z = b0 + b1 IC + b2 IC^2 + b3 API'/10 mm + b4 clip(dIC, -0.03, 0.03) + b5 1[IC = 0]

Least squares over all analysed pixel-dates with a valid API' and 0 <= IC <= 1. The fit is accumulated per calendar
date (X'X, X'y), so the leave-one-date-out (LODO) MSE and the acquisition-date block bootstrap (2,000 replicates)
are exact. The corrected anomaly subtracts only the illumination part, centred to zero mean over the fitted
pixel-dates:

    z_c = z - D,   D = f(IC, dIC) - f_bar,   f = b1 IC + b2 IC^2 + b4 clip(dIC, -0.03, 0.03) + b5 1[IC = 0]

f_bar (the mean of f over the fitted pixel-dates) is saved as the last row of coefficients.csv.

Outputs: RESULT_DIR/step6_correction/coefficients.csv (estimate and 95 % date-block bootstrap CI), fit_summary.csv
         with --apply: DATA_DIR/<site>/nowater/B11_standardized_anomaly/z_corrected/<site>_nowater_B11_z_corrected_<date>.tif
Run:  python step6_correction_model.py               fit
      python step6_correction_model.py --apply [site ...]   write corrected z with the fitted coefficients
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import common as c
import config as cfg

SEED_BOOT = 261011


def date_blocks(info: cfg.SiteInfo, blocks: dict) -> int:
    st = c.load_stacks(info)
    api = c.api_stack(info, st["dates"])
    valid = st["use"] & np.isfinite(api) & (st["ic"] >= 0) & (st["ic"] <= 1)
    k = len(c.TERMS)
    for t, date in enumerate(st["dates"]):
        m = valid[t]
        if not m.any():
            continue
        x = c.design(st["ic"][t, m], st["dic"][t, m], api[t, m] / cfg.API_UNIT_MM)
        y = st["z"][t, m]
        b = blocks.setdefault(date, [0.0, 0.0, np.zeros((k, k)), np.zeros(k), np.zeros(k)])
        b[0] += m.sum(); b[1] += y @ y; b[2] += x.T @ x; b[3] += x.T @ y; b[4] += x.sum(0)
    print(f"  {info.name}: {int(valid.sum()):,} pixel-dates")
    return int(valid.sum())


def solve(w, xtx, xty):
    return np.linalg.solve(np.tensordot(w, xtx, 1), np.tensordot(w, xty, 1))


def sse(w, n, yy, xtx, xty, beta):
    return float(w @ yy - 2 * beta @ np.tensordot(w, xty, 1) + beta @ np.tensordot(w, xtx, 1) @ beta), float(w @ n)


def fit() -> None:
    out = cfg.result_dir("step6_correction")
    blocks = {}
    for info in cfg.SITES:
        date_blocks(info, blocks)
    dates = sorted(blocks)
    n = np.array([blocks[d][0] for d in dates]); yy = np.array([blocks[d][1] for d in dates])
    xtx = np.array([blocks[d][2] for d in dates]); xty = np.array([blocks[d][3] for d in dates])
    ones = np.ones(len(dates))
    beta = solve(ones, xtx, xty)
    s, nn = sse(ones, n, yy, xtx, xty, beta)
    cv = [0.0, 0.0]
    for i in range(len(dates)):              # leave one acquisition date out
        tw = ones.copy(); tw[i] = 0
        ew = np.zeros(len(dates)); ew[i] = 1
        a, b = sse(ew, n, yy, xtx, xty, solve(tw, xtx, xty))
        cv[0] += a; cv[1] += b
    rng = np.random.default_rng(SEED_BOOT)
    draws = []
    for _ in range(cfg.N_BOOT):              # acquisition-date block bootstrap
        w = np.bincount(rng.integers(0, len(dates), len(dates)), minlength=len(dates)).astype(float)
        if (w == 0).any():
            draws.append(solve(w, xtx, xty))
    draws = np.array(draws)
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    g = beta.copy(); g[[0, 3]] = 0                       # illumination terms only (no intercept, no API')
    f_bar = float(sum(blocks[d][4] for d in dates) @ g / nn)
    coef = pd.DataFrame({"term": c.TERMS + ["f_bar"], "estimate": np.r_[beta, f_bar], "CI95_low": np.r_[lo, np.nan],
                         "CI95_high": np.r_[hi, np.nan]})
    coef.to_csv(out / "coefficients.csv", index=False)
    pd.DataFrame([{"acquisition_dates": len(dates), "pixel_dates": int(nn), "training_MSE": s / nn,
                   "LODO_MSE": cv[0] / cv[1], "IC_turning_point": -beta[1] / (2 * beta[2])}]).to_csv(
        out / "fit_summary.csv", index=False)
    print(coef.round(5).to_string(index=False))
    print(f"  {len(dates)} dates, {int(nn):,} pixel-dates, LODO MSE {cv[0] / cv[1]:.6f}\n  saved {out}")


def apply(sites) -> None:
    coef = c.read_coefficients()
    for info in sites:
        st = c.load_stacks(info)
        zc = c.correct(st["z"], st["ic"], st["dic"], coef)
        zc[~st["use"]] = np.nan
        out = info.folder / "B11_standardized_anomaly" / "z_corrected"
        out.mkdir(parents=True, exist_ok=True)
        template = info.folder / f"{info.prefix}_CopernicusGLO30_DEM.tif"
        for t, d in enumerate(st["dates"]):
            c.write_like(out / f"{info.prefix}_B11_z_corrected_{d}.tif", zc[t].reshape(st["shape"]), template)
        print(f"  {info.name}: corrected z written to {out}")


if __name__ == "__main__":
    if "--apply" in sys.argv:
        apply(cfg.sites_from_args([a for a in sys.argv[1:] if a != "--apply"]))
    else:
        fit()

