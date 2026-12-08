"""Step 7: Fig. 3 of the paper (construction of z and its dependence on illumination).

  (a) day-of-year climatology of B11 for one Mudeungsan pixel with the sliding window
  (b) z of the same pixel on its acquisition dates
  (c) column-normalized density p(z | IC), development sites pooled, with the bin mean (95 % date-block CI) and the
      10th-90th percentiles; pixel-dates per IC bin below
  (d) bin mean z by IC, pooled and per site; pixel-dates per bin and site below
IC = 0 is its own bin, drawn one bin step left of the (0, 0.05] bin.

Input: RESULT_DIR/step5_IC_bins.  Output: RESULT_DIR/figures/Figure3.png and .pdf
Run:  python step7_figure3.py
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates  # noqa: E402
import matplotlib.patheffects  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as cfg  # noqa: E402

SRC = cfg.RESULT_DIR / "step5_IC_bins"
MM = 1 / 25.4
DOUBLE = 183 * MM
INK, MUTED, GRID = "#262626", "#707070", "#e8e8e8"
BLUE, ORANGE = "#2b7bba", "#e0661c"
C_OTHER, C_POS, C_NEG = "#c4c4c4", "#d6604d", BLUE
SITE_STYLE = {"Juwangsan": ("#0072B2", "s"), "Palgongsan": ("#D55E00", "^"), "Mudeungsan": ("#009E73", "D")}
X0 = -0.025                    # x position of the IC = 0 bin
BAR_W = 0.036
IC_LIM = (X0 - 0.03, 1.0)
Y_RANGE = (-2.8, 2.7)
IC_XLABEL = "Illumination condition, IC (hillshade / 255)"
CI_LABEL = "95% CI (date-block bootstrap)"
W_SLIDE = (60, 90, 120)        # window positions illustrated in (a)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7,
    "axes.labelsize": 7, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.3,
    "axes.linewidth": 0.7, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.1,
    "lines.markersize": 2.6, "legend.frameon": True, "legend.edgecolor": "#cfcfcf", "legend.framealpha": 0.95,
    "legend.fancybox": True, "legend.borderpad": 0.4, "legend.handlelength": 1.8, "legend.labelspacing": 0.35,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white", "figure.facecolor": "white",
    "mathtext.default": "regular"})


# ------------------------------------------------------------------ helpers
def tint(color, f):
    r = np.array(matplotlib.colors.to_rgb(color))
    return tuple(1 - f * (1 - r))


def panel_label(ax, letter, title):
    ax.set_title(f"({letter})  {title}", loc="left", fontweight="bold")


def zero_line(ax):
    ax.axhline(0, color=MUTED, lw=0.6, ls=(0, (4, 2.5)), zorder=1)


def ticks(ax):
    ax.set_xticks([X0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0", "0.2", "0.4", "0.6", "0.8", "1.0"])


def read_bins(name):
    t = pd.read_csv(SRC / f"{name}_IC_bin_means.csv")
    t.loc[t.hi == 0, "center"] = X0
    return t


def climatology(doy, v):
    """Window mean and SD for every day of year (NaN with fewer than 5 observations)."""
    d = np.arange(1, 366)
    off = ((doy[None, :] - d[:, None] + 182) % 365) - 182
    w = (off >= -cfg.WINDOW_BEFORE) & (off <= cfg.WINDOW_AFTER)
    vv = np.where(w, v[None, :], np.nan)
    mean, sd = np.nanmean(vv, 1), np.nanstd(vv, 1, ddof=1)
    mean[w.sum(1) < cfg.MIN_REFERENCE] = np.nan
    return d, mean, sd


def smooth_doy(v, k=15):
    """Display smoothing of the plotted climatology line (circular interpolation, k-day running mean)."""
    v = np.asarray(v, float)
    x = np.arange(len(v)); ok = np.isfinite(v)
    xx = np.r_[x[ok] - len(v), x[ok], x[ok] + len(v)]
    filled = np.interp(x, xx, np.tile(v[ok], 3))
    pad = np.r_[filled[-k:], filled, filled[:k]]
    return np.convolve(pad, np.ones(k) / k, mode="same")[k:-k]


# ------------------------------------------------------------------ panels
def density_panel(ax, hist, t):
    """Column-normalized p(z | IC) with the 10th / 90th percentiles and the bin mean (95 % CI)."""
    h = hist.copy()
    h.loc[h.IC_hi <= 0.5 / 255, "IC_lo"] = 2 * X0          # IC = 0 column widened to its slot
    ex = np.r_[np.sort(h.IC_lo.unique()), h.IC_hi.max()]
    ez = np.r_[np.sort(h.z_lo.unique()), h.z_hi.max()]
    cnt = h.pivot_table(index="IC_lo", columns="z_lo", values="count").to_numpy()
    col_n = h.groupby("IC_lo").column_n.first().to_numpy().astype(float)
    dens = cnt / np.maximum(col_n[:, None], 1) / np.diff(ez)[None, :]
    dens[col_n < 1000] = np.nan
    mesh = ax.pcolormesh(ex, ez, dens.T, cmap="Greys", vmin=0, vmax=1.15 * np.nanpercentile(dens, 99.7),
                         shading="flat", rasterized=True, zorder=0)
    s = t[t.n >= 100]
    for col, lab in (("z_p10", "10th–90th pct."), ("z_p90", None)):
        ax.plot(s.center, s[col], color=INK, lw=0.8, ls=(0, (3, 1.6)), zorder=3, label=lab)
    ax.fill_between(s.center, s.CI95_low, s.CI95_high, color=BLUE, alpha=0.35, lw=0, zorder=4, label=CI_LABEL)
    ax.plot(s.center, s.mean_z, "-o", ms=2.8, color=BLUE, mfc=BLUE, mec=BLUE, zorder=5, label="Mean", clip_on=False)
    zero_line(ax)
    ax.set_xlim(*IC_LIM); ax.set_ylim(*Y_RANGE); ax.grid(False)
    ticks(ax)
    return mesh


def colorbar(fig, ax, mesh, label):
    w = 0.01 / max(ax.get_position().width, 1e-9)
    cax = ax.inset_axes([1.02, 0.0, min(w, 0.035), 1.0])
    cb = fig.colorbar(mesh, cax=cax)
    cb.outline.set_linewidth(0.6); cb.ax.tick_params(labelsize=5.8, length=2, width=0.5, pad=1.5)
    cb.ax.grid(False)
    cb.set_label(label, fontsize=6.5, labelpad=3)


def mean_points(ax, t, color, label):
    s = t[(t.n >= 100) & np.isfinite(t.mean_z)].sort_values("center")
    eb = ax.errorbar(s.center, s.mean_z, yerr=[s.mean_z - s.CI95_low, s.CI95_high - s.mean_z], fmt="none",
                     ecolor=color, elinewidth=0.6, capsize=1.8, capthick=0.6, alpha=0.6, zorder=3, label=CI_LABEL)
    for art in (*eb.lines[1], *eb.lines[2]):
        art.set_clip_on(False)
    ax.scatter(s.center, s.mean_z, s=14, color=color, edgecolor="white", linewidth=0.4, zorder=4, label=label,
               clip_on=False)


def count_axis(axn):
    axn.set_xlim(*IC_LIM); axn.set_xlabel(IC_XLABEL)
    axn.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2, integer=True))
    axn.set_ylabel("Pixel-dates\n(millions)", fontsize=6.3, linespacing=1.0)
    ticks(axn)


def main() -> None:
    ts = pd.read_csv(SRC / "Mudeungsan_example_pixel_timeseries.csv", dtype={"date": str})
    ts["t"] = pd.to_datetime(ts.date)
    doy = ts.doy.to_numpy()
    d, clim, _ = climatology(doy, ts.B11.to_numpy())
    pooled, sites = read_bins("Pooled"), {n: read_bins(n) for n in SITE_STYLE}
    hist = pd.read_csv(SRC / "Pooled_IC_z_histogram.csv")

    fig = plt.figure(figsize=(DOUBLE, 128 * MM))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.5, 0.76], hspace=0.32, left=0.08, right=0.99, bottom=0.08,
                             top=0.96)
    r1 = outer[0].subgridspec(1, 2, width_ratios=[1, 2.3], wspace=0.22)

    # (a) climatology with the sliding window
    a = fig.add_subplot(r1[0])
    a.scatter(doy, ts.B11, s=3, color=C_OTHER, lw=0, label="HLS dates, all years")
    a.plot(d, smooth_doy(clim), color=INK, lw=1.3, label="DOY climatology")
    a.set(xlim=(1, 366), ylabel="B11 reflectance", xlabel="Day of year")
    a.set_xticks([1, 60, 121, 182, 244, 305, 366])
    lo_, hi_ = a.get_ylim()
    span = hi_ - lo_
    yb = hi_ + 0.05 * span
    for k, w0 in enumerate(W_SLIDE):
        a.axvspan(w0 - cfg.WINDOW_BEFORE, w0 + cfg.WINDOW_AFTER, color=ORANGE, alpha=0.10 + 0.06 * k, lw=0, zorder=0)
        a.plot([w0 - cfg.WINDOW_BEFORE, w0 + cfg.WINDOW_AFTER], [yb, yb], color=ORANGE, lw=0.9)
        a.scatter([w0], [clim[w0 - 1]], s=22, color=ORANGE, edgecolor="white", lw=0.5, zorder=5)
    a.annotate("", xy=(W_SLIDE[-1] + 32, yb), xytext=(W_SLIDE[-1] + 15, yb),
               arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=0.9, mutation_scale=7))
    a.text(W_SLIDE[-1] + 36, yb, "±15-day window\n→ mean μ, SD σ", fontsize=5.4, color=ORANGE, ha="left",
           va="center")
    a.set_ylim(lo_, hi_ + 0.20 * span)
    panel_label(a, "a", "DOY climatology")
    a.legend(loc="lower right", fontsize=5.5, borderaxespad=0.2, frameon=False, handlelength=1.0)

    # (b) z of the pixel
    b = fig.add_subplot(r1[1])
    pos = (ts.z > 0).to_numpy()
    b.axhline(0, color=INK, lw=0.7)
    b.scatter(ts.t[pos], ts.z[pos], s=8, facecolor="none", edgecolor=C_POS, lw=0.6, zorder=3, label="> 0")
    b.scatter(ts.t[~pos], ts.z[~pos], s=8, facecolor="none", edgecolor=C_NEG, lw=0.6, zorder=3, label="≤ 0")
    lim = 1.1 * float(np.nanmax(np.abs(ts.z)))
    b.set(ylabel=r"$z_{i,t} = (B11 - \mu)/\sigma$", ylim=(-lim, lim), xlabel="HLS acquisition date",
          xlim=(pd.Timestamp(2015, 11, 1), pd.Timestamp(2026, 8, 31)))
    b.xaxis.set_major_locator(matplotlib.dates.YearLocator(2))
    b.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    panel_label(b, "b", "Anomaly from the DOY climatology")
    b.legend(loc="lower right", ncol=2, fontsize=5.5, borderaxespad=0.2, frameon=False, handletextpad=0.2)

    # (c) p(z | IC), (d) bin means
    r2 = outer[1].subgridspec(1, 3, width_ratios=[1, 0.36, 1], wspace=0.0)
    ga = r2[0].subgridspec(2, 1, height_ratios=[2.6, 1], hspace=0.08)
    gb = r2[2].subgridspec(2, 1, height_ratios=[2.6, 1], hspace=0.08)
    c_ax = fig.add_subplot(ga[0]); c_n = fig.add_subplot(ga[1], sharex=c_ax)
    d_ax = fig.add_subplot(gb[0]); d_n = fig.add_subplot(gb[1], sharex=d_ax)

    mesh = density_panel(c_ax, hist, pooled)
    colorbar(fig, c_ax, mesh, "p(z | IC)")
    c_ax.set_ylabel(r"Standardized B11 anomaly, $z_{i,t}$")
    h, l = c_ax.get_legend_handles_labels()
    keep = [l.index(s) for s in ("Mean", CI_LABEL, "10th–90th pct.")]
    names = {"Mean": r"Bin mean $\bar{z}_b$", CI_LABEL: "95% CI"}
    c_ax.legend([h[i] for i in keep], [names.get(l[i], l[i]) for i in keep], loc="upper center", ncol=3,
                borderaxespad=0.3, columnspacing=1.0, handlelength=1.5)
    plt.setp(c_ax.get_xticklabels(), visible=False)
    panel_label(c_ax, "c", "Distribution of " + r"$z_{i,t}$" + " by IC")

    mean_points(d_ax, pooled, INK, "Pooled")
    for name, t in sites.items():
        col, mk = SITE_STYLE[name]
        t = t[t.n >= 100]
        d_ax.scatter(t.center, t.mean_z, s=13, marker=mk, facecolor="none", edgecolor=col, linewidth=0.8,
                     zorder=3, label=name, clip_on=False)
    zero_line(d_ax)
    d_ax.set(xlim=IC_LIM, ylabel=r"Bin mean $\bar{z}_b$")
    h, l = d_ax.get_legend_handles_labels()
    order = [l.index(s) for s in ("Pooled", CI_LABEL, *SITE_STYLE)]
    d_ax.legend([h[i] for i in order], ["Pooled (3 sites)", "95% CI, pooled (date-block bootstrap)", *SITE_STYLE],
                loc="lower right", borderaxespad=0.3)
    plt.setp(d_ax.get_xticklabels(), visible=False)
    panel_label(d_ax, "d", "Bin mean " + r"$\bar{z}_b$" + " by IC")

    bottom = 0
    for name, t in sites.items():
        col = SITE_STYLE[name][0]
        m = t.n.to_numpy() / 1e6
        d_n.bar(t.center, m, width=BAR_W, bottom=bottom, color=tint(col, 0.55), edgecolor=col, lw=0.4, label=name)
        bottom = bottom + m
    d_n.legend(loc="upper left", ncol=3, fontsize=5.8, borderaxespad=0.2, handlelength=1.0, columnspacing=0.8,
               borderpad=0.25)
    d_n.set_ylim(0, 1.6 * float(np.max(bottom)))
    count_axis(d_n)
    c_n.bar(pooled.center, pooled.n / 1e6, width=BAR_W, color=tint(BLUE, 0.55), edgecolor=BLUE, lw=0.5)
    count_axis(c_n)
    c_n.set_ylim(d_n.get_ylim())

    out = cfg.result_dir("figures")
    for ext, kw in (("png", {"dpi": 600}), ("pdf", {})):
        fig.savefig(out / f"Figure3.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)
    print(f"  saved {out / 'Figure3.png'} and .pdf")


if __name__ == "__main__":
    main()
