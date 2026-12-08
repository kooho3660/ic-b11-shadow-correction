"""Step 8: validation of the correction at held-out sites (Table II of the paper).

Coefficients: a development site is corrected with the model fitted to the other two development sites (leave one
site out, with f_bar of those two); every other site (config.EXTERNAL, config.EXTREME, or any site added there) with
the model fitted to all three. Steps 1-4 must have been run for every site, and step 6 is not needed.

Per site, before and after correction (z_c = z - D, D = f(IC, dIC) - f_bar):
  IC-bin flatness    n-weighted SD of the bin means of z over the IC bins (IC = 0, then 0.05 wide) with >= 1000
                     pixel-dates; pixel-dates with a valid API'
  dIC-bin flatness   the same over the dIC bins inside the clip range (|dIC| <= 0.03)
  mean z at IC = 0   pixel-dates with a valid API'
  IC amplitude       range over IC 0-1 of a quadratic fitted (weights sqrt(n)) to the IC-bin means with >= 1000
                     pixel-dates; all analysed pixel-dates
  dIC amplitude      |slope| x 0.06 of a line fitted the same way to the dIC-bin means inside the clip range
  API' slope         least-squares slope of z on API' (z per 10 mm)

Outputs: RESULT_DIR/step8_validation/validation_table.csv (as Table II), validation_values.csv (unrounded),
         bins_<site>.csv (bin means before / after), coefficients_<fit>.csv
Run:  python step8_validation.py [site ...]      (default: the development, external and extreme sites)
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import common as c
import config as cfg
import step6_correction_model as s6

if hasattr(sys.stdout, "reconfigure"):    # the printed table has Δ and → (consoles without these characters)
    sys.stdout.reconfigure(errors="replace")

GRID = np.linspace(0.0, 1.0, 1001)


def fit(train: list[cfg.SiteInfo], cache: dict) -> dict:
    """Least-squares coefficients of the full model on the training sites and f_bar of their pixel-dates."""
    for info in train:
        if info.name not in cache:
            blocks = {}
            s6.date_blocks(info, blocks)
            cache[info.name] = [sum(b[i] for b in blocks.values()) for i in (0, 2, 3, 4)]   # N, X'X, X'y, sum X
    n = sum(cache[s.name][0] for s in train)
    xtx = sum(cache[s.name][1] for s in train)
    xty = sum(cache[s.name][2] for s in train)
    sx = sum(cache[s.name][3] for s in train)
    beta = np.linalg.solve(xtx, xty)
    g = beta.copy(); g[[0, 3]] = 0                       # illumination part: no intercept, no API'
    return dict(zip(c.TERMS, beta)) | {"f_bar": float(sx @ g / n)}


def weighted_sd(v, n):
    w = n / n.sum()
    return float(np.sqrt(np.sum(w * (v - np.sum(w * v)) ** 2)))


def bin_means(idx, k, *values):
    n = np.bincount(idx, minlength=k).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return n, [np.bincount(idx, v, k) / n for v in values]


def evaluate(info: cfg.SiteInfo, coef: dict, out) -> dict:
    st = c.load_stacks(info)
    api = c.api_stack(info, st["dates"]) / cfg.API_UNIT_MM
    ic, dic = st["ic"], st["dic"]
    u = st["use"] & (ic >= 0) & (ic <= 1)
    ua = u & np.isfinite(api)
    z = st["z"]
    zc = c.correct(z, ic, dic, coef)
    r = {"site": info.name}
    # flatness and mean z at IC = 0 (pixel-dates with API')
    nic, nd = len(cfg.IC_UPPER) + 1, len(cfg.DIC_EDGES) - 1
    n_i, (mi0, mi1) = bin_means(c.ic_bin_index(ic[ua]), nic, z[ua], zc[ua])
    n_d, (md0, md1) = bin_means(c.dic_bin_index(dic[ua]), nd, z[ua], zc[ua])
    ki, kd = n_i >= cfg.MIN_BIN_N, c.dic_inside_clip() & (n_d > 0)
    for lab, mi, md in (("before", mi0, md0), ("after", mi1, md1)):
        r[f"IC_flatness_{lab}"] = weighted_sd(mi[ki], n_i[ki])
        r[f"dIC_flatness_{lab}"] = weighted_sd(md[kd], n_d[kd])
    r["IC0_mean_before"], r["IC0_mean_after"] = mi0[0], mi1[0]
    # amplitudes (all analysed pixel-dates)
    bi, bd = c.ic_bin_index(ic[u]), c.dic_bin_index(dic[u])
    a_i, (ai0, ai1) = bin_means(bi, nic, z[u], zc[u])
    a_d, (ad0, ad1) = bin_means(bd, nd, z[u], zc[u])
    xi, xd = c.ic_bin_x(), c.dic_bin_x()
    pi = a_i >= cfg.MIN_BIN_N
    pd_ = (a_d >= cfg.MIN_BIN_N) & (np.abs(xd) < cfg.CLIP_C)
    for lab, mi, md in (("before", ai0, ad0), ("after", ai1, ad1)):
        q = np.polyfit(xi[pi], mi[pi], 2, w=np.sqrt(a_i[pi]))
        r[f"IC_amplitude_{lab}"] = float(np.ptp(np.polyval(q, GRID)))
        r[f"dIC_amplitude_{lab}"] = abs(float(np.polyfit(xd[pd_], md[pd_], 1, w=np.sqrt(a_d[pd_]))[0])) * 2 * cfg.CLIP_C
    pd.DataFrame({"binning": ["IC"] * nic + ["dIC"] * nd, "x": np.r_[xi, xd], "n": np.r_[a_i, a_d],
                  "mean_z": np.r_[ai0, ad0], "mean_z_corrected": np.r_[ai1, ad1]}).to_csv(
        out / f"bins_{info.name}.csv", index=False)
    # API' slope
    for lab, v in (("before", z), ("after", zc)):
        m = u & np.isfinite(api) & np.isfinite(v)
        r[f"API_slope_{lab}"] = float(np.polyfit(api[m], v[m], 1)[0])
    r["pixel_dates"] = int(u.sum())
    print(f"  {info.name}: IC-bin flatness {r['IC_flatness_before']:.3f} -> {r['IC_flatness_after']:.3f}, "
          f"mean z at IC = 0 {r['IC0_mean_before']:+.2f} -> {r['IC0_mean_after']:+.2f}", flush=True)
    return r


def table(t: pd.DataFrame) -> pd.DataFrame:
    s = lambda x, f: f.format(x).replace("-", "−")  # noqa: E731
    rows = []
    for r in t.itertuples(index=False):
        red_i = 100 * (1 - r.IC_flatness_after / r.IC_flatness_before)
        red_d = 100 * (1 - r.dIC_flatness_after / r.dIC_flatness_before)
        rows.append({"Validation": r.validation, "Site": r.site,
                     "IC-bin flatness": f"{r.IC_flatness_before:.3f} → {r.IC_flatness_after:.3f} ({s(-red_i, '{:+.0f}')}%)",
                     "ΔIC-bin flatness": f"{r.dIC_flatness_before:.3f} → {r.dIC_flatness_after:.3f} ({s(-red_d, '{:+.0f}')}%)",
                     "IC amplitude": f"{r.IC_amplitude_before:.2f} → {r.IC_amplitude_after:.2f}",
                     "ΔIC amplitude": f"{r.dIC_amplitude_before:.2f} → {r.dIC_amplitude_after:.2f}",
                     "z̄b at IC = 0": f"{s(r.IC0_mean_before, '{:+.2f}')} → {s(r.IC0_mean_after, '{:+.2f}')}",
                     "API′ slope (z per 10 mm)": f"{s(r.API_slope_before, '{:+.3f}')} → {s(r.API_slope_after, '{:+.3f}')}"})
    return pd.DataFrame(rows)


def main() -> None:
    out = cfg.result_dir("step8_validation")
    targets = cfg.sites_from_args(sys.argv[1:], default=cfg.ALL_SITES)
    cache = {}
    full = fit(cfg.SITES, cache)
    pd.DataFrame({"term": list(full), "estimate": list(full.values())}).to_csv(out / "coefficients_all_three.csv",
                                                                               index=False)
    rows = []
    for info in targets:
        if info in cfg.SITES:
            coef = fit([s for s in cfg.SITES if s != info], cache)
            pd.DataFrame({"term": list(coef), "estimate": list(coef.values())}).to_csv(
                out / f"coefficients_without_{info.name}.csv", index=False)
            group = "Development (LOSO)"
        else:
            coef, group = full, "External, Korea" if info in cfg.EXTERNAL else "Extreme shadow" if info in cfg.EXTREME \
                else "External"
        rows.append({"validation": group} | evaluate(info, coef, out))
    t = pd.DataFrame(rows)
    t.to_csv(out / "validation_values.csv", index=False)
    table(t).to_csv(out / "validation_table.csv", index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table(t).to_string(index=False))
    print(f"  saved {out}")


if __name__ == "__main__":
    main()
