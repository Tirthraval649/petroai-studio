"""
Dynamic Publication-Grade Techlog & Analytical Figure Generator for PetroAI Studio.
Generates the full suite of Techlog well-log displays, FZI histograms, EDA matrices,
8-model benchmarks, SI-unit PIML compliance plots, SHAP attributions, and a dynamic
Graphical Abstract for ANY user-uploaded dataset and ANY number of selected wells.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
from matplotlib.colors import ListedColormap

from .petrophysics_models import greenberg_castagna, sonic_violation_rates

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["axes.unicode_minus"] = False

PRT_COLORS = {1: "#9CA3AF", 2: "#8B4513", 3: "#2CA02C", 4: "#DC2626"}
PARADIGM_COLORS = {
    "Tree Ensembles (NumPy)": "#1D4ED8",
    "Depth-Window MLPs (NumPy)": "#0D9488",
    "Physics-Constrained (PIML)": "#D97706",
}


# =============================================================================
# 1. TECHLOG-STYLE MULTI-TRACK WELL LOG RENDERER (ANY WELL, CORED OR UNCORED)
# =============================================================================
def _draw_hdr_entry(ax_h, y_bot, height, label, left_val, unit, right_val,
                    color="#000000", ls="-", lw=1.8, dots=False, bar_fill=None, split_bar=None):
    y_mid = y_bot + height * 0.50
    y_top = y_bot + height * 0.84
    ax_h.text(0.50, y_top, label, fontsize=8.8, fontweight="bold", ha="center", va="center", color=color)
    if split_bar is not None:
        c_l, c_r, sp = split_bar
        ax_h.add_patch(patches.Rectangle((0.04, y_mid - 0.05), (sp - 0.04), 0.11, fc=c_l, ec="black", lw=0.6))
        ax_h.add_patch(patches.Rectangle((sp, y_mid - 0.05), (0.96 - sp), 0.11, fc=c_r, ec="black", lw=0.6))
    elif bar_fill is not None:
        ax_h.add_patch(patches.Rectangle((0.04, y_mid - 0.05), 0.92, 0.11, fc=bar_fill, ec=color, lw=0.8))
    elif dots:
        ax_h.plot([0.22, 0.78], [y_mid, y_mid], "o", color=color, markersize=5.2)
    else:
        ax_h.plot([0.04, 0.96], [y_mid, y_mid], color=color, linestyle=ls, linewidth=lw)

    ax_h.text(0.03, y_bot + height * 0.14, f"{left_val}", fontsize=7.3, fontweight="bold", ha="left", va="center", color=color)
    ax_h.text(0.50, y_bot + height * 0.14, unit, fontsize=7.2, fontweight="bold", ha="center", va="center", color="#1E293B")
    ax_h.text(0.97, y_bot + height * 0.14, f"{right_val}", fontsize=7.3, fontweight="bold", ha="right", va="center", color=color)


def _setup_grid(ax, dmin, dmax, is_log=False, log_min=0.2, log_max=2000.0):
    ax.set_ylim(dmax, dmin)
    span = max(dmax - dmin, 10.0)
    step_maj = 50.0 if span > 120 else (20.0 if span > 50 else 10.0)
    step_min = step_maj / 5.0
    for dm in np.arange(np.ceil(dmin / step_min) * step_min, dmax, step_min):
        ax.axhline(dm, color="#CBD5E1", lw=0.5, zorder=1)
    for dM in np.arange(np.ceil(dmin / step_maj) * step_maj, dmax, step_maj):
        ax.axhline(dM, color="#94A3B8", lw=1.0, zorder=1)

    if is_log:
        ax.set_xscale("log")
        ax.set_xlim(log_min, log_max)
        p0, p1 = int(np.floor(np.log10(log_min))), int(np.ceil(np.log10(log_max)))
        for dec in range(p0, p1 + 1):
            for m in range(1, 10):
                val = m * (10.0 ** dec)
                if log_min < val < log_max:
                    ax.axvline(val, color="#94A3B8" if m == 1 else "#E2E8F0", lw=0.8 if m == 1 else 0.45, zorder=1)
    else:
        ax.set_xlim(0, 1)
        for xv in np.linspace(0.2, 0.8, 4):
            ax.axvline(xv, color="#CBD5E1", lw=0.55, zorder=1)

    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("black")
        sp.set_linewidth(1.8)


def render_techlog_plot(w, tracks, out_path, title, fig_w=12.5, fig_h=7.4, dpi=240):
    weight_map = {
        "GR": 1.05, "MD": 0.62, "RES": 1.12, "NUC": 1.12, "SONIC": 1.08,
        "SONIC_DTCO": 1.08, "SONIC_DTSM": 1.08, "SONIC_ERR": 1.02,
        "VSH": 0.96, "POR": 1.00, "SW": 0.96, "FZI": 0.98, "PERM": 1.08,
        "PRT_ACT": 0.88, "PRT_PRED": 0.88,
    }
    weights = [weight_map.get(t, 1.0) for t in tracks]
    tot_w = sum(weights)

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor="#FFFCE6")
    fig.text(0.50, 0.965, title, fontsize=14.5, fontweight="bold", ha="center", va="center", color="#0F172A")

    L, R = 0.015, 0.985
    W_all = R - L
    cur_x = L
    d = w["DEPTH"]
    dmin, dmax = float(d[0]), float(d[-1])
    has_core = len(w["CORE_D"]) > 0
    du = w.get("depth_unit", "m").upper()

    for t in tracks:
        cw = W_all * (weight_map.get(t, 1.0) / tot_w)
        ax_t = fig.add_axes([cur_x, 0.885, cw, 0.048], facecolor="white")
        ax_h = fig.add_axes([cur_x, 0.725, cw, 0.160], facecolor="white")
        ax   = fig.add_axes([cur_x, 0.025, cw, 0.692], facecolor="white")

        for a in (ax_t, ax_h):
            a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_edgecolor("black"); sp.set_linewidth(1.8)

        if t == "GR":
            ax_t.text(0.5, 0.5, "Gamma Ray", fontsize=11.0, fontweight="bold", ha="center", va="center")
            _draw_hdr_entry(ax_h, 0.65, 0.31, "BS", 6, "IN", 16, "#7B1818", split_bar=("#7B1818", "#BFBFBF", 0.30))
            _draw_hdr_entry(ax_h, 0.33, 0.31, "CALI", 6, "IN", 16, "#475569", lw=1.5)
            _draw_hdr_entry(ax_h, 0.01, 0.31, "GR", 0, "GAPI", 150, "#3F7D00", lw=1.7)
            _setup_grid(ax, dmin, dmax)
            bs_n = (w.get("BS", 8.5) - 6.0) / 10.0
            cal_n = np.clip((w["CALI"] - 6.0) / 10.0, 0.0, 1.0)
            gr_n = np.clip(w["GR"] / 150.0, 0.0, 1.0)
            ax.fill_betweenx(d, bs_n, cal_n, where=(cal_n >= bs_n), facecolor="#CBD5E1", zorder=2)
            ax.axvline(bs_n, color="black", lw=1.2, zorder=3)
            ax.plot(cal_n, d, color="#475569", lw=1.0, zorder=3)
            ax.plot(gr_n, d, color="#3F7D00", lw=1.3, zorder=4)

        elif t == "MD":
            ax_t.text(0.5, 0.5, "MD", fontsize=11.0, fontweight="bold", ha="center", va="center")
            ax_h.text(0.5, 0.52, f"DEPTH\n({du})", fontsize=8.5, fontweight="bold", ha="center", va="center")
            ax.set_ylim(dmax, dmin); ax.set_xlim(0, 1); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("black"); sp.set_linewidth(1.8)
            span = max(dmax - dmin, 10.0)
            step_maj = 50.0 if span > 120 else (20.0 if span > 50 else 10.0)
            for dM in np.arange(np.ceil(dmin / step_maj) * step_maj, dmax, step_maj):
                if (dM - dmin) < span * 0.03 or (dmax - dM) < span * 0.03:
                    continue
                ax.plot([0.0, 0.16], [dM, dM], color="black", lw=1.6)
                ax.plot([0.84, 1.0], [dM, dM], color="black", lw=1.6)
                ax.text(0.50, dM, f"{int(round(dM))}", fontsize=8.8, fontweight="bold", ha="center", va="center")

        elif t == "RES":
            ax_t.text(0.5, 0.5, "Resistivity", fontsize=11.0, fontweight="bold", ha="center", va="center")
            _draw_hdr_entry(ax_h, 0.35, 0.32, "RT", 0.2, "OHMM", 2000, "#DC2626", ls="-", lw=1.7)
            _draw_hdr_entry(ax_h, 0.02, 0.32, "RXO", 0.2, "OHMM", 2000, "#2563EB", ls=":", lw=1.6)
            _setup_grid(ax, dmin, dmax, is_log=True, log_min=0.2, log_max=2000.0)
            ax.plot(np.clip(w["RXO"], 0.2, 2000.0), d, color="#2563EB", ls=":", lw=1.1, zorder=3)
            ax.plot(np.clip(w["RT"], 0.2, 2000.0), d, color="#DC2626", lw=1.3, zorder=4)

        elif t == "NUC":
            ax_t.text(0.5, 0.5, "Nuclear Logs", fontsize=11.0, fontweight="bold", ha="center", va="center")
            _draw_hdr_entry(ax_h, 0.35, 0.32, "RHOB", 1.65, "G/C3", 2.65, "#DC2626", lw=1.7)
            _draw_hdr_entry(ax_h, 0.02, 0.32, "NPHI", 0.60, "V/V", 0.0, "#1D4ED8", ls="--", bar_fill="#FCA5A5")
            _setup_grid(ax, dmin, dmax)
            rh_n = np.clip((w["RHOB"] - 1.65) / 1.0, 0.0, 1.0)
            np_n = np.clip((0.60 - w["NPHI"]) / 0.60, 0.0, 1.0)
            ax.fill_betweenx(d, rh_n, np_n, where=(rh_n < np_n), facecolor="#EF4444", alpha=0.82, zorder=2)
            ax.plot(np_n, d, color="#1D4ED8", ls="--", lw=1.2, zorder=3)
            ax.plot(rh_n, d, color="#DC2626", lw=1.3, zorder=4)

        elif t == "SONIC":
            ax_t.text(0.5, 0.5, "Sonic Logs", fontsize=11.0, fontweight="bold", ha="center", va="center")
            _draw_hdr_entry(ax_h, 0.35, 0.32, "DTSM", 240, "US/F", 40, "#DB2777", lw=1.7)
            _draw_hdr_entry(ax_h, 0.02, 0.32, "DTCO", 240, "US/F", 40, "#4D7C0F", lw=1.7)
            _setup_grid(ax, dmin, dmax)
            ax.plot(np.clip((240.0 - w["DTSM"]) / 200.0, 0.0, 1.0), d, color="#DB2777", lw=1.2, zorder=3)
            ax.plot(np.clip((240.0 - w["DTCO"]) / 200.0, 0.0, 1.0), d, color="#4D7C0F", lw=1.2, zorder=4)

        elif t == "SONIC_DTCO":
            ax_t.text(0.5, 0.5, "DTCO Prediction", fontsize=10.2, fontweight="bold", ha="center", va="center")
            _draw_hdr_entry(ax_h, 0.35, 0.32, "DTCO_REF", 140, "US/F", 50, "#0F172A", lw=1.7)
            _draw_hdr_entry(ax_h, 0.02, 0.32, "DTCO_PRED", 140, "US/F", 50, "#DC2626", ls="--", lw=1.7)
            _setup_grid(ax, dmin, dmax)
            if w["HAS_DTCO"]:
                co_plot = np.where(w["DTCO_MEASURED"], np.clip((140.0 - w["DTCO"]) / 90.0, 0, 1), np.nan)
                ax.plot(co_plot, d, color="#0F172A", lw=1.35, zorder=3)
            ax.plot(np.clip((140.0 - w["DTCO_PRED"]) / 90.0, 0, 1), d, color="#DC2626", ls="--", lw=1.3, zorder=4)

        elif t == "SONIC_DTSM":
            ax_t.text(0.5, 0.5, "DTSM Prediction", fontsize=10.2, fontweight="bold", ha="center", va="center")
            _draw_hdr_entry(ax_h, 0.35, 0.32, "DTSM_REF", 240, "US/F", 80, "#0F172A", lw=1.7)
            _draw_hdr_entry(ax_h, 0.02, 0.32, "DTSM_PRED", 240, "US/F", 80, "#1D4ED8", ls="--", lw=1.7)
            _setup_grid(ax, dmin, dmax)
            if w["HAS_DTSM"]:
                sm_plot = np.where(w["DTSM_MEASURED"], np.clip((240.0 - w["DTSM"]) / 160.0, 0, 1), np.nan)
                ax.plot(sm_plot, d, color="#0F172A", lw=1.35, zorder=3)
            ax.plot(np.clip((240.0 - w["DTSM_PRED"]) / 160.0, 0, 1), d, color="#1D4ED8", ls="--", lw=1.3, zorder=4)

        elif t == "SONIC_ERR":
            ax_t.text(0.5, 0.5, "Sonic Error", fontsize=10.8, fontweight="bold", ha="center", va="center")
            _draw_hdr_entry(ax_h, 0.35, 0.32, "ERR_DTCO", -15, "US/F", 15, "#DC2626", lw=1.6)
            _draw_hdr_entry(ax_h, 0.02, 0.32, "ERR_DTSM", -15, "US/F", 15, "#1D4ED8", lw=1.6)
            _setup_grid(ax, dmin, dmax)
            ax.axvline(0.5, color="black", lw=1.1, zorder=2)
            err_sm = np.clip(((w["DTSM_PRED"] - w["DTSM"]) + 15.0) / 30.0, 0, 1)
            err_co = np.clip(((w["DTCO_PRED"] - w["DTCO"]) + 15.0) / 30.0, 0, 1)
            if w["HAS_DTSM"]:
                err_sm = np.where(w["DTSM_MEASURED"], err_sm, np.nan)
            if w["HAS_DTCO"]:
                err_co = np.where(w["DTCO_MEASURED"], err_co, np.nan)
            ax.plot(err_sm, d, color="#1D4ED8", lw=0.9, alpha=0.8, zorder=3)
            ax.plot(err_co, d, color="#DC2626", lw=1.05, zorder=4)

        elif t == "VSH":
            ax_t.text(0.5, 0.5, "Shale Volume", fontsize=10.8, fontweight="bold", ha="center", va="center")
            _draw_hdr_entry(ax_h, 0.02, 0.32, "VSH", 0, "V/V", 1, "#0F172A", split_bar=("#9CA3AF", "#FEF08A", 0.50))
            _setup_grid(ax, dmin, dmax)
            vsh = np.clip(w["VSH"], 0, 1)
            ax.fill_betweenx(d, 0, vsh, facecolor="#9CA3AF", zorder=2)
            ax.fill_betweenx(d, vsh, 1, facecolor="#FEF08A", zorder=2)
            ax.plot(vsh, d, color="black", lw=1.35, zorder=4)

        elif t == "POR":
            ax_t.text(0.5, 0.5, "Porosity", fontsize=11.0, fontweight="bold", ha="center", va="center")
            _draw_hdr_entry(ax_h, 0.35, 0.32, "PHIT", 0.5, "V/V", 0, "#1D4ED8", lw=1.7)
            if has_core:
                _draw_hdr_entry(ax_h, 0.02, 0.32, "PHI_CORE", 0.5, "V/V", 0, "#DC2626", dots=True)
            _setup_grid(ax, dmin, dmax)
            ax.plot(np.clip((0.5 - w["PHIT"]) / 0.5, 0, 1), d, color="#1D4ED8", lw=1.3, zorder=4)
            if has_core:
                ax.plot(np.clip((0.5 - w["CORE_PHI"]) / 0.5, 0, 1), w["CORE_D"], "o", color="#DC2626", markersize=4.8, zorder=5)

        elif t == "SW":
            ax_t.text(0.5, 0.5, "Saturation", fontsize=10.8, fontweight="bold", ha="center", va="center")
            _draw_hdr_entry(ax_h, 0.02, 0.32, "SW", 1, "V/V", 0, "#0F172A", split_bar=("#4D7C0F", "#BAE6FD", 0.55))
            _setup_grid(ax, dmin, dmax)
            sw_n = np.clip(1.0 - w["SW"], 0, 1)  # Hydrocarbon saturation S_hc = 1 - S_w (Dandekar PDF p. 99)
            ax.fill_betweenx(d, 0, sw_n, facecolor="#4D7C0F", zorder=2)
            ax.fill_betweenx(d, sw_n, 1.0, facecolor="#E0F2FE", zorder=2)
            ax.plot(sw_n, d, color="black", lw=1.3, zorder=4)

        elif t == "FZI":
            ax_t.text(0.5, 0.5, "FZI", fontsize=11.0, fontweight="bold", ha="center", va="center")
            _draw_hdr_entry(ax_h, 0.35, 0.32, "FZI_REF", 0, "µm", 30, "#DC2626", lw=1.7)
            if has_core:
                _draw_hdr_entry(ax_h, 0.02, 0.32, "FZI_CORE", 0, "µm", 30, "#1D4ED8", dots=True)
            _setup_grid(ax, dmin, dmax)
            if has_core:
                ax.plot(np.clip(w["CORE_FZI"] / 30.0, 0, 1), w["CORE_D"], "o", color="#1D4ED8", markersize=4.8, zorder=4)
            ax.plot(np.clip(w["FZI_REF"] / 30.0, 0, 1), d, color="#DC2626", lw=1.3, zorder=5)

        elif t == "PERM":
            ax_t.text(0.5, 0.5, "Permeability", fontsize=10.8, fontweight="bold", ha="center", va="center")
            _draw_hdr_entry(ax_h, 0.35, 0.32, "PERM_PRED", 0.01, "mD", 10000, "#DC2626", lw=1.8)
            if has_core:
                _draw_hdr_entry(ax_h, 0.02, 0.32, "PERM_CORE", 0.01, "mD", 10000, "#1D4ED8", dots=True)
            _setup_grid(ax, dmin, dmax, is_log=True, log_min=0.01, log_max=10000.0)
            perm_curve = w.get("PERM_PRED", w["PERM_REF"])
            ax.plot(np.clip(perm_curve, 0.01, 10000.0), d, color="#DC2626", lw=1.35, zorder=4)
            if has_core:
                ax.plot(np.clip(w["CORE_K"], 0.01, 10000.0), w["CORE_D"], "o", color="#1D4ED8",
                        markeredgecolor="black", markeredgewidth=0.35, markersize=5.2, zorder=5)

        elif t in ("PRT_ACT", "PRT_PRED"):
            is_act = (t == "PRT_ACT")
            hdr_txt = "Reference\nRock Type" if is_act else "Predicted\nRock Type"
            sub_txt = "PRT_REF" if is_act else "PRT_PRED"
            arr = w["PRT_REF"] if is_act else w.get("PRT_PRED", w["PRT_REF"])

            ax_t.text(0.5, 0.5, hdr_txt, fontsize=9.6, fontweight="bold", ha="center", va="center", linespacing=1.02)
            ax_h.text(0.5, 0.72, sub_txt, fontsize=8.8, fontweight="bold", ha="center", va="center")
            for sx, sc, st in [(0.05, PRT_COLORS[1], "PRT1"), (0.28, PRT_COLORS[2], "PRT2"),
                               (0.51, PRT_COLORS[3], "PRT3"), (0.74, PRT_COLORS[4], "PRT4")]:
                ax_h.add_patch(patches.Rectangle((sx, 0.16), 0.20, 0.22, fc=sc, ec="black", lw=0.6))
                ax_h.text(sx + 0.10, 0.04, st, fontsize=6.2, fontweight="bold", ha="center", va="bottom")

            ax.set_ylim(dmax, dmin); ax.set_xlim(0, 1); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("black"); sp.set_linewidth(1.8)
            cmap_p = ListedColormap([PRT_COLORS[1], PRT_COLORS[2], PRT_COLORS[3], PRT_COLORS[4]])
            ax.imshow(arr[:, np.newaxis], aspect="auto", cmap=cmap_p, vmin=1, vmax=4,
                      extent=[0, 1, d[-1], d[0]], interpolation="nearest", zorder=2)

        cur_x += cw

    fig.savefig(out_path, dpi=dpi, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)


# =============================================================================
# 2. ANALYTICAL & BENCHMARK CHARTS
# =============================================================================
def _fzi_edges(fzi, cutoffs, count):
    """Retain all positive values and put class cutoffs on actual bin boundaries."""
    low = min(0.1, float(fzi.min()) * 0.99)
    high = max(30., float(fzi.max()) * 1.01, max(cutoffs) * 1.01)
    return np.unique(np.r_[np.geomspace(low, high, count), cutoffs])


def render_fzi_histogram(w, cutoffs, out_path, dpi=300):
    fzi = w["FZI_PRED"]
    c1, c2, c3 = cutoffs
    edges = _fzi_edges(fzi, cutoffs, 75)
    counts, _ = np.histogram(fzi, bins=edges)
    rel_freq = counts / max(counts.sum(), 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = edges[1:] - edges[:-1]
    colors = [PRT_COLORS[1] if c < c1 else (PRT_COLORS[2] if c < c2 else (PRT_COLORS[3] if c < c3 else PRT_COLORS[4]))
              for c in centers]

    cdf = np.cumsum(rel_freq)
    fig = plt.figure(figsize=(10.5, 7.6), dpi=dpi, facecolor="#FFFDE4")
    fig.patches.append(patches.Rectangle((0.005, 0.006), 0.990, 0.988, transform=fig.transFigure,
                                         fc="none", ec="black", lw=3.0, zorder=20))
    fig.text(0.50, 0.922, "Histogram of  FZI_PRED (µm)", ha="center", va="center", fontsize=20, fontweight="bold")
    fig.text(0.50, 0.872, f"Well: {w['well_name']}", ha="center", va="center", fontsize=17, fontweight="bold")

    ax1 = fig.add_axes([0.11, 0.15, 0.78, 0.63], facecolor="white")
    ax2 = ax1.twinx()
    ax1.bar(edges[:-1], rel_freq, width=widths, align="edge", color=colors, edgecolor="none", zorder=3)
    ax2.plot(edges[1:], cdf, color="black", lw=2.6, zorder=6)

    for cx in [c1, c2, c3]:
        cy = float(np.interp(cx, edges[1:], cdf))
        ax2.plot([cx, cx], [0.0, cy], color="black", lw=2.4, ls="--", zorder=7)

    ax1.set_xscale("log")
    ax1.set_xlim(edges[0], edges[-1])
    ax1.set_xlabel("Flow Zone Indicator FZI_PRED (µm)", fontsize=13, fontweight="bold", labelpad=8)
    ax1.set_ylabel("Relative Frequency", fontsize=13, fontweight="bold")
    ax2.set_ylabel("Cumulative Frequency (CDF)", fontsize=13, fontweight="bold")
    ax1.set_ylim(0, max(float(rel_freq.max()) * 1.16, 0.04))
    ax2.set_ylim(0, 1.04)
    ax1.grid(True, ls=":", color="#64748B", alpha=0.8, zorder=1)
    for sp in list(ax1.spines.values()) + list(ax2.spines.values()):
        sp.set_linewidth(2.2); sp.set_edgecolor("black")

    leg = [patches.Patch(color=PRT_COLORS[i], label=lbl) for i, lbl in [
        (1, f"PRT 1: Poor (< {c1:.3f} µm)"),
        (2, f"PRT 2: Moderate ({c1:.3f}–{c2:.3f} µm)"),
        (3, f"PRT 3: Good ({c2:.3f}–{c3:.3f} µm)"),
        (4, f"PRT 4: Excellent (≥ {c3:.3f} µm)"),
    ]]
    ax1.legend(handles=leg, loc="upper left", frameon=True, facecolor="white", edgecolor="black", fontsize=9.8)
    fig.savefig(out_path, dpi=dpi, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)


def render_correlation_heatmap(w, out_path, dpi=260):
    arrs = [w["GR"], w["RHOB"], w["NPHI"], w["RT"], w["VSH"], w["PHIT"], w["SW"],
            w["DTCO"], w["DTSM"], w["LOGK_REF"], w["PRT_REF"].astype(float)]
    names = ["GR (GAPI)", "RHOB (g/cm³)", "NPHI (V/V)", "RT (Ohm·m)", "VSH (V/V)",
             "PHIT (V/V)", "SW (V/V)", "DTCO (µs/ft)", "DTSM (µs/ft)", "log₁₀ K (mD)", "Ref. PRT_REF"]
    n = len(arrs)
    # Constant logs have undefined Pearson correlation, including on the diagonal.
    with np.errstate(invalid="ignore", divide="ignore"):
        mat = np.corrcoef(arrs)
    constant = np.ptp(arrs, axis=1) == 0
    mat[constant, :] = mat[:, constant] = np.nan

    fig, ax = plt.subplots(figsize=(12.8, 10.6), dpi=dpi, facecolor="white")
    fig.subplots_adjust(left=0.17, bottom=0.18, right=0.88, top=0.91)
    masked = np.ma.masked_where(np.triu(np.ones_like(mat, dtype=bool), k=1), mat)
    cmap = plt.cm.RdBu_r.copy(); cmap.set_bad(color="white")
    im = ax.imshow(masked, cmap=cmap, vmin=-1, vmax=1, aspect="equal")

    for i in range(n):
        for j in range(i + 1):
            val = mat[i, j]
            ax.add_patch(patches.Rectangle((j - 0.5, i - 0.5), 1, 1, fc="none", ec="white", lw=1.8))
            ax.text(j, i, f"{val:.2f}" if np.isfinite(val) else "N/A", ha="center", va="center",
                    color="white" if abs(val) > 0.48 else "#0F172A", fontsize=10.5, fontweight="bold")

    ax.add_patch(patches.Rectangle((-0.48, 6.52), 7.0, 3.96, fc="none", ec="#DC2626", ls="--", lw=2.4, zorder=6))
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=11, fontweight="bold")
    ax.set_yticklabels(names, fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    info = (
        f"PETROPHYSICAL CORRELATION SUMMARY ({w['well_name']}):\n"
        f"• Reference log₁₀ K vs. PHIT (r = {mat[9,5]:+.2f}), RHOB (r = {mat[9,1]:+.2f}), SW (r = {mat[9,6]:+.2f})\n"
        f"• Rock Type (PRT) vs. log₁₀ K (r = {mat[10,9]:+.2f}), PHIT (r = {mat[10,5]:+.2f}), GR (r = {mat[10,0]:+.2f})\n"
        f"• Sonic DTCO / DTSM vs. NPHI (r = {mat[7,2]:+.2f} / {mat[8,2]:+.2f}), RHOB (r = {mat[7,1]:+.2f})"
    )
    ax.text(0.41, 0.80, info.replace("+nan", "N/A").replace("nan", "N/A"), transform=ax.transAxes, fontsize=10.2, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.55", fc="#F8FAFC", ec="#1D4ED8", lw=1.8))
    ax.set_title(f"{w['well_name']} — 11×11 Petrophysical, Sonic, Permeability & Rock Type Correlation Heatmap",
                 fontsize=14.2, fontweight="bold", pad=16)

    cax = fig.add_axes([0.895, 0.18, 0.025, 0.71])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Pearson Correlation Coefficient (r)", fontsize=12, fontweight="bold")
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return mat


def render_crossplot_matrix(w, out_path, dpi=220):
    keys = ["GR", "RHOB", "NPHI", "LOGRT", "DTCO", "DTSM", "VSH", "PHIT", "SW"]
    lbls = ["GR", "RHOB", "NPHI", "log₁₀RT", "DTCO", "DTSM", "VSH", "PHIT", "SW"]
    n = len(keys)
    fig, axes = plt.subplots(n, n, figsize=(15.5, 14.5), dpi=dpi, facecolor="white")
    fig.subplots_adjust(hspace=0.14, wspace=0.14, top=0.91, bottom=0.06, left=0.06, right=0.98)
    fig.suptitle(f"{w['well_name']} — 9×9 Multi-Log Pairwise Cross-Plot & Marginal Distribution Matrix",
                 fontsize=16, fontweight="bold", y=0.968)

    step = max(1, len(w["DEPTH"]) // 450)
    idx = np.arange(0, len(w["DEPTH"]), step)
    c_arr = [PRT_COLORS.get(int(v), "#8B4513") for v in w["PRT_REF"][idx]]

    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if i == j:
                ax.hist(w[keys[i]], bins=22, color="#2563EB", edgecolor="white", lw=0.5, alpha=0.86)
                ax.text(0.5, 0.82, lbls[i], transform=ax.transAxes, ha="center", va="center",
                        fontsize=10.5, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="#EFF6FF", ec="#1D4ED8", lw=1.1))
            else:
                ax.scatter(w[keys[j]][idx], w[keys[i]][idx], c=c_arr, s=6, alpha=0.6, edgecolors="none", rasterized=True)
                ax.grid(True, ls=":", lw=0.45, color="#CBD5E1")
            if i < n - 1:
                ax.set_xticks([])
            else:
                ax.tick_params(axis="x", labelsize=7.5)
                ax.set_xlabel(lbls[j], fontsize=10, fontweight="bold")
            if j > 0 or i == 0:
                ax.set_yticks([])
            else:
                ax.tick_params(axis="y", labelsize=7.5)
                ax.set_ylabel(lbls[i], fontsize=10, fontweight="bold")

    leg = [patches.Patch(color=PRT_COLORS[k], label=f"PRT {k}") for k in [1, 2, 3, 4]]
    fig.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.52, 0.938), ncol=4, frameon=True, fontsize=11)
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)


def render_sonic_benchmarks(sonic_rows, w_test, out_bar_path, out_parity_path, dpi=260):
    models = [r["model"] for r in sonic_rows][::-1]
    cols = [PARADIGM_COLORS[r["paradigm"]] for r in sonic_rows][::-1]
    y = np.arange(len(models))

    fig, axes = plt.subplots(2, 3, figsize=(17.2, 8.8), dpi=dpi, facecolor="white")
    fig.subplots_adjust(wspace=0.28, hspace=0.32, left=0.22, right=0.97, top=0.88, bottom=0.08)
    fig.suptitle(f"Validation / Selection Well ({w_test['well_name']}) — Sonic Log Benchmark (DTCO & DTSM)",
                 fontsize=15.0, fontweight="bold", y=0.96)

    specs = [
        (axes[0, 0], "DTCO_R2",   "A. DTCO R² (Dimensionless)", True),
        (axes[0, 1], "DTCO_RMSE", "B. DTCO RMSE (µs/ft)", False),
        (axes[0, 2], "DTCO_MAE",  "C. DTCO MAE (µs/ft)", False),
        (axes[1, 0], "DTSM_R2",   "D. DTSM R² (Dimensionless)", True),
        (axes[1, 1], "DTSM_RMSE", "E. DTSM RMSE (µs/ft)", False),
        (axes[1, 2], "DTSM_MAE",  "F. DTSM MAE (µs/ft)", False),
    ]
    for ax, key, title, higher_better in specs:
        vals = [r[key] for r in sonic_rows][::-1]
        bars = ax.barh(y, vals, color=cols, height=0.62, edgecolor="#0F172A", lw=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels(models if ax in (axes[0, 0], axes[1, 0]) else [""] * len(models), fontsize=9.0, fontweight="bold")
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=6)
        ax.grid(axis="x", ls=":", color="#CBD5E1")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        vmax = max(max(vals), 0.1)
        vmin = min(0.0, min(vals) * 1.15)
        if vmin < 0.0:
            ax.axvline(0.0, color="#475569", lw=0.9, ls="--")
        ax.set_xlim(vmin, vmax * 1.18)
        for b, v in zip(bars, vals):
            ax.text(max(v, 0) + vmax * 0.02, b.get_y() + b.get_height()/2,
                    f"{v:.3f}" if "R2" in key else f"{v:.2f}", va="center", fontsize=8.8, fontweight="bold")

    leg = [patches.Patch(color=v, label=k) for k, v in PARADIGM_COLORS.items()]
    fig.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.56, 0.925), ncol=3, frameon=True, fontsize=10.2)
    fig.savefig(out_bar_path, dpi=dpi, facecolor="white")
    plt.close(fig)

    # Parity Crossplot for Best Sonic Model
    best_s = max(sonic_rows, key=lambda r: r["mean_R2"])
    fig2, axp = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=dpi, facecolor="white")
    fig2.subplots_adjust(wspace=0.25, top=0.84, bottom=0.14, left=0.08, right=0.97)
    fig2.suptitle(f"Validation Well ({w_test['well_name']}) — Reference vs. Predicted Sonic Parity (Selected: {best_s['model']})",
                  fontsize=14.0, fontweight="bold", y=0.96)

    for ax, act, prd, nm, r2v, rmsev in [
        (axp[0], w_test["DTCO"], w_test["DTCO_PRED"], "DTCO (µs/ft)", best_s["DTCO_R2"], best_s["DTCO_RMSE"]),
        (axp[1], w_test["DTSM"], w_test["DTSM_PRED"], "DTSM (µs/ft)", best_s["DTSM_R2"], best_s["DTSM_RMSE"]),
    ]:
        measured = w_test[nm[:4] + "_MEASURED"]
        use = measured if measured.any() else np.ones_like(measured)
        act, prd = act[use], prd[use]
        lo, hi = float(min(act.min(), prd.min()) * 0.95), float(max(act.max(), prd.max()) * 1.05)
        c_pts = [PRT_COLORS.get(int(p), "#1D4ED8") for p in w_test["PRT_REF"][use]]
        ax.scatter(act, prd, c=c_pts, s=18, alpha=0.72, edgecolors="none", zorder=3)
        ax.plot([lo, hi], [lo, hi], "k--", lw=2.0, label="1:1 Parity Line", zorder=4)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        source = "Measured" if measured.any() else "Generated"
        ax.set_xlabel(f"{source} {nm}", fontsize=11.5, fontweight="bold")
        ax.set_ylabel(f"Predicted {nm}", fontsize=11.5, fontweight="bold")
        ax.set_title(f"{nm}  |  R² = {r2v:.4f}, RMSE = {rmsev:.2f} µs/ft", fontsize=12, fontweight="bold")
        ax.grid(True, ls=":", color="#CBD5E1")
        ax.legend(loc="upper left", frameon=True)

    fig2.savefig(out_parity_path, dpi=dpi, facecolor="white")
    plt.close(fig2)


def render_piml_compliance(w_test, out_path, dpi=260, gardner_coefficient=0.31):
    vp_ms = 304800.0 / w_test["DTCO"]
    _, violations = sonic_violation_rates(w_test["DTCO_PIML"], w_test["DTSM_PIML"])
    vp_pi = 304800.0 / w_test["DTCO_PIML"]
    vs_pi = 304800.0 / w_test["DTSM_PIML"]
    rhob  = w_test["RHOB"]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.3), dpi=dpi, facecolor="white")
    fig.subplots_adjust(wspace=0.24, top=0.83, bottom=0.14, left=0.07, right=0.97)
    fig.suptitle(f"Physics-Informed ML (PIML) SI Rock-Physics Compliance — {w_test['well_name']}",
                 fontsize=15.5, fontweight="bold", y=0.96)

    ax1 = axes[0]
    vp_g = np.linspace(min(vp_ms.min(), vp_pi.min()) * .9, max(vp_ms.max(), vp_pi.max()) * 1.1, 200)
    ax1.scatter(vp_ms, rhob, c="#2563EB", s=18, alpha=0.55, label="Reference Wireline Data", zorder=2)
    ax1.scatter(vp_pi[::2], rhob[::2], c="#0D9488", s=22, marker="^", alpha=0.78, label="PIML Regularized Predictions", zorder=3)
    ax1.plot(vp_g, gardner_coefficient * (vp_g ** 0.25), "r--", lw=2.6, label=f"Calibrated Gardner ρb = {gardner_coefficient:.4f}·Vp^0.25", zorder=4)
    ax1.set_xlabel("Compressional Velocity Vp (m/s)  [304,800 / DTCO]", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Bulk Density RHOB (g/cm³)", fontsize=11.5, fontweight="bold")
    ax1.set_title("A. Gardner's Velocity–Density Law (SI Units)", fontsize=12.5, fontweight="bold")
    ax1.grid(True, ls=":", color="#CBD5E1")
    ax1.legend(loc="lower right", frameon=True, fontsize=9.5)

    ax2 = axes[1]
    ax2.fill_between(vp_g, vp_g / np.sqrt(2.0), vp_g.max() * 1.05, color="#FEE2E2", alpha=0.75,
                     label="Outside PIML constraint (Vs > Vp/√2)", zorder=1)
    ax2.plot(vp_g, vp_g / np.sqrt(2.0), "k:", lw=2.0, label="PIML boundary (Vp = √2·Vs)", zorder=3)
    ax2.scatter(vp_pi, vs_pi, c="#10B981", s=18, alpha=0.72,
                label=f"PIML predictions ({violations:.2f}% ν < 0; enforced post-prediction)", zorder=4)
    ax2.plot(vp_g, greenberg_castagna(vp_g, 0.), color="#D97706", ls="--", lw=2.5,
             label="Greenberg–Castagna Sand: Vs = 0.80416·Vp − 855.88 m/s", zorder=5)
    ax2.plot(vp_g, greenberg_castagna(vp_g, 1.), color="#7C3AED", ls="-.", lw=2.0,
             label="Greenberg–Castagna Shale: Vs = 0.76969·Vp − 867.35 m/s", zorder=5)
    ax2.set_xlim(vp_g.min(), vp_g.max())
    ax2.set_ylim(max(600.0, float(vs_pi.min()) * 0.82), float(vp_g.max() / np.sqrt(2.0)) * 1.05)
    ax2.set_xlabel("Compressional Velocity Vp (m/s)  [304,800 / DTCO]", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel("Shear Velocity Vs (m/s)  [304,800 / DTSM]", fontsize=11.5, fontweight="bold")
    ax2.set_title("B. Greenberg–Castagna & Elastodynamic Ordering", fontsize=12.5, fontweight="bold")
    ax2.grid(True, ls=":", color="#CBD5E1")
    ax2.legend(loc="upper left", frameon=True, fontsize=9.2)

    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)


def render_permeability_benchmarks(perm_rows, w_test, eval_idx, on_core, out_bar_path, out_parity_path, dpi=260):
    models = [r["model"] for r in perm_rows][::-1]
    cols = [PARADIGM_COLORS[r["paradigm"]] for r in perm_rows][::-1]
    y = np.arange(len(models))

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4), dpi=dpi, facecolor="white")
    fig.subplots_adjust(wspace=0.26, left=0.22, right=0.97, top=0.83, bottom=0.13)
    tag = f"{len(eval_idx)} Verified Core Plugs" if on_core else f"{len(eval_idx)} Petrophysical Depth Samples"
    fig.suptitle(f"Validation / Selection Well ({w_test['well_name']}) — Permeability Benchmark on log₁₀(K) ({tag})",
                 fontsize=14.4, fontweight="bold", y=0.96)

    for ax, key, title in [
        (axes[0], "R2",   "A. log₁₀(K) R² (Dimensionless)"),
        (axes[1], "RMSE", "B. log₁₀(K) RMSE (log₁₀ mD)"),
        (axes[2], "MAE",  "C. log₁₀(K) MAE (log₁₀ mD)"),
    ]:
        vals = [r[key] for r in perm_rows][::-1]
        bars = ax.barh(y, vals, color=cols, height=0.60, edgecolor="#0F172A", lw=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels(models if ax == axes[0] else [""] * len(models), fontsize=9.0, fontweight="bold")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.grid(axis="x", ls=":", color="#CBD5E1")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        vmax = max(max(vals), 0.1)
        vmin = min(0.0, min(vals) * 1.15)
        if vmin < 0.0:
            ax.axvline(0.0, color="#475569", lw=0.9, ls="--")
        ax.set_xlim(vmin, vmax * 1.20)
        for b, v in zip(bars, vals):
            ax.text(max(v, 0) + vmax * 0.02, b.get_y() + b.get_height()/2, f"{v:.3f}", va="center", fontsize=8.8, fontweight="bold")

    fig.savefig(out_bar_path, dpi=dpi, facecolor="white")
    plt.close(fig)

    # Parity Cross-Plot (Log-Log mD)
    best_p = max(perm_rows, key=lambda r: r["R2"])
    fig2, ax = plt.subplots(figsize=(8.4, 7.3), dpi=dpi, facecolor="white")
    act_k = (10.0 ** w_test["CORE_MATCHED_LOGK"]) if on_core else w_test["PERM_REF"][eval_idx]
    prd_k = w_test["PERM_PRED"][eval_idx]
    prt_sub = w_test["PRT_REF"][eval_idx]

    for c in [1, 2, 3, 4]:
        m = (prt_sub == c)
        if np.any(m):
            ax.scatter(act_k[m], prd_k[m], c=PRT_COLORS[c], s=46 if on_core else 22, alpha=0.85,
                       edgecolors="black", linewidths=0.45, label=f"PRT {c}", zorder=4)

    lo = min(.01, act_k.min() * .9, prd_k.min() * .9)
    hi = max(15000., act_k.max() * 1.1, prd_k.max() * 1.1)
    grid_k = np.geomspace(lo, hi, 100)
    ax.plot(grid_k, grid_k, "k-", lw=2.0, label="1:1 Parity", zorder=3)
    ax.plot(grid_k, grid_k * (10 ** 0.5), "k--", lw=1.2, alpha=0.7, label="±0.5 log₁₀ mD")
    ax.plot(grid_k, grid_k / (10 ** 0.5), "k--", lw=1.2, alpha=0.7)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Measured Core Permeability (mD)" if on_core else "Reference Permeability (mD)", fontsize=12, fontweight="bold")
    ax.set_ylabel(f"Predicted Permeability — {best_p['model']} (mD)", fontsize=11.5, fontweight="bold")
    med_f = best_p.get("Median_Factor", 10.0 ** best_p["MAE"])
    ax.set_title(
        f"{w_test['well_name']} — Permeability Cross-Plot ({best_p['model']})\n"
        f"R² = {best_p['R2']:.4f}  |  RMSE = {best_p['RMSE']:.3f} log₁₀ mD  |  Median Factor = {med_f:.2f}×",
        fontsize=12.0, fontweight="bold", pad=10
    )
    ax.grid(True, which="both", ls=":", color="#CBD5E1")
    ax.legend(loc="upper left", frameon=True, fontsize=10)
    fig2.savefig(out_parity_path, dpi=dpi, facecolor="white")
    plt.close(fig2)


def render_prt_confusion_matrix(best_prt_row, w_test, out_path, dpi=260, prt_diagnostics=None):
    cm_norm = np.array(best_prt_row["confusion_matrix_norm"], dtype=float)
    fig, ax = plt.subplots(figsize=(8.6, 7.2), dpi=dpi, facecolor="white")
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)

    for i in range(4):
        for j in range(4):
            val = cm_norm[i, j]
            ax.add_patch(patches.Rectangle((j - 0.5, i - 0.5), 1, 1, fc="none", ec="white", lw=2.2))
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                    color="white" if val > 50 else "#0F172A", fontsize=13.5, fontweight="bold")

    lbls = ["PRT 1\n(Poor)", "PRT 2\n(Moderate)", "PRT 3\n(Good)", "PRT 4\n(Excellent)"]
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(lbls, fontsize=11, fontweight="bold")
    ax.set_yticklabels(lbls, fontsize=11, fontweight="bold")
    ax.set_xlabel(f"Predicted Hydraulic Rock Type — {best_prt_row['model']}", fontsize=11.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Reference Hydraulic Rock Type (PRT_REF)", fontsize=11.5, fontweight="bold")
    title_lines = [
        f"Reference Rock Type (PRT_REF 1–4) Confusion Matrix — {w_test['well_name']}",
        f"Selected: {best_prt_row['model']}  |  PRT_REF Acc = {best_prt_row['Accuracy']:.1f}%",
    ]
    if prt_diagnostics and prt_diagnostics.get("plug_acc_pct") is not None and prt_diagnostics.get("n_plugs", 0) > 0:
        sh_acc = prt_diagnostics["shale_acc_pct"]
        pl_acc = prt_diagnostics["plug_acc_pct"]
        n_pl = prt_diagnostics["n_plugs"]
        title_lines[1] = f"Selected: {best_prt_row['model']}  |  PRT_REF Acc = {best_prt_row['Accuracy']:.1f}% (Shale Rule = {sh_acc:.1f}%)"
        title_lines.append(
            f"Discrete Core-Plug FZI Acc = {pl_acc:.1f}% (n = {n_pl})  |  "
            f"Weighted F1 = {best_prt_row['Weighted_F1']:.1f}%  |  κ = {best_prt_row['Kappa']:.3f}"
        )
    else:
        title_lines[1] += f"  |  Weighted F1 = {best_prt_row['Weighted_F1']:.1f}%  |  κ = {best_prt_row['Kappa']:.3f}"
    fig.set_size_inches(9.2, 7.6)
    ax.set_title("\n".join(title_lines), fontsize=10.8, fontweight="bold", pad=12)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Row-Normalized Agreement with PRT_REF (%)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)


def render_shap_suite(shap_data, out_beeswarm_path, out_bars_path, dpi=260):
    feats = shap_data["features"]
    X_sub = shap_data["X_sub"]
    # Min-max normalize X_sub per column to [0,1] for clean Low->High beeswarm coloring
    X_min = X_sub.min(axis=0, keepdims=True)
    X_max = X_sub.max(axis=0, keepdims=True)
    X_col = (X_sub - X_min) / np.maximum(X_max - X_min, 1e-6)

    fig, axes = plt.subplots(2, 2, figsize=(16.2, 10.6), dpi=dpi, facecolor="white")
    fig.subplots_adjust(hspace=0.32, wspace=0.36, top=0.88, bottom=0.08, left=0.14, right=0.91)
    fig.suptitle("NumPy Gradient Boosted Trees SHAP Values for Sonic, Permeability & Reference Rock Type",
                 fontsize=15.0, fontweight="bold", y=0.96)

    rng = np.random.default_rng(42)
    panels = [
        (axes[0, 0], "DTCO", "A. Compressional Sonic (DTCO)", "SHAP Value (µs/ft)"),
        (axes[0, 1], "DTSM", "B. Shear Sonic (DTSM)", "SHAP Value (µs/ft)"),
        (axes[1, 0], "PERM", "C. Permeability (log₁₀ K)", "SHAP Value (log₁₀ mD)"),
        (axes[1, 1], "PRT",  "D. Rock type PRT 4 vs. others", "SHAP Value (Log-Odds)"),
    ]
    sc_last = None
    for ax, key, title, xlbl in panels:
        vals = np.array(shap_data[key]["vals"])
        means = np.mean(np.abs(vals), axis=0)
        order = np.argsort(means)  # ascending y=0..6 so top row is highest |SHAP|!
        for yi, fi in enumerate(order):
            jit = rng.normal(0, 0.11, size=len(vals))
            sc_last = ax.scatter(vals[:, fi], yi + jit, c=X_col[:, fi], cmap="coolwarm",
                                 vmin=0, vmax=1, s=18, alpha=0.82, edgecolors="none", zorder=3)
        ax.axvline(0.0, color="#0F172A", ls="--", lw=1.4, zorder=2)
        ax.set_yticks(range(len(feats)))
        ax.set_yticklabels([f"{feats[fi]} (|SHAP|={means[fi]:.2f})" for fi in order], fontsize=10.2, fontweight="bold")
        ax.set_title(title, fontsize=12.2, fontweight="bold", pad=8)
        ax.set_xlabel(xlbl, fontsize=10.8, fontweight="bold")
        ax.grid(True, ls=":", color="#CBD5E1")

    cax = fig.add_axes([0.93, 0.14, 0.016, 0.70])
    cb = fig.colorbar(sc_last, cax=cax)
    cb.set_ticks([0, 1]); cb.set_ticklabels(["Low", "High"])
    cb.set_label("Feature Magnitude (Low → High)", fontsize=11.5, fontweight="bold")
    fig.savefig(out_beeswarm_path, dpi=dpi, facecolor="white")
    plt.close(fig)

    # 4-Panel Global Mean |SHAP| Bar Summary
    fig2, axes2 = plt.subplots(1, 4, figsize=(17.5, 5.4), dpi=dpi, facecolor="white")
    fig2.subplots_adjust(wspace=0.34, left=0.06, right=0.98, top=0.82, bottom=0.14)
    fig2.suptitle("NumPy Gradient Boosted Trees Mean |SHAP| Importance Across Sonic, Permeability & Reference Rock Types",
                  fontsize=14.4, fontweight="bold", y=0.96)

    for ax, key, title, bar_col in [
        (axes2[0], "DTCO", "A. DTCO\nMean |SHAP| (µs/ft)", "#0D9488"),
        (axes2[1], "DTSM", "B. DTSM\nMean |SHAP| (µs/ft)", "#059669"),
        (axes2[2], "PERM", "C. Permeability\nMean |SHAP| (log₁₀ mD)", "#2563EB"),
    ]:
        means = np.array(shap_data[key]["mean_abs"])
        order = np.argsort(means)
        y = np.arange(len(feats))
        bars = ax.barh(y, means[order], color=bar_col, height=0.62, edgecolor="#0F172A", lw=0.8)
        ax.set_yticks(y); ax.set_yticklabels([feats[i] for i in order], fontsize=10.5, fontweight="bold")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.grid(axis="x", ls=":", color="#CBD5E1")
        vmax = max(float(means.max()), 0.05)
        ax.set_xlim(0, vmax * 1.24)
        for b, v in zip(bars, means[order]):
            ax.text(v + vmax * 0.03, b.get_y() + b.get_height()/2, f"{v:.2f}", va="center", fontsize=9.2, fontweight="bold")

    # Panel D: Stacked PRT 1-4 cumulative log-odds
    ax4 = axes2[3]
    tot_prt = np.array(shap_data["PRT"]["mean_abs"])
    per_cls = np.array(shap_data["PRT"]["per_class_mean_abs"])  # (4, 7)
    order4 = np.argsort(tot_prt)
    y = np.arange(len(feats))
    left_acc = np.zeros(len(feats))
    for c in range(4):
        seg = per_cls[c, order4]
        ax4.barh(y, seg, left=left_acc, height=0.62, color=PRT_COLORS[c + 1], edgecolor="#0F172A", lw=0.5, label=f"PRT {c+1}")
        left_acc += seg
    ax4.set_yticks(y); ax4.set_yticklabels([feats[i] for i in order4], fontsize=10.5, fontweight="bold")
    ax4.set_title("D. Rock Types (PRT 1–4)\nCumulative |SHAP| (Log-Odds)", fontsize=11.5, fontweight="bold")
    ax4.grid(axis="x", ls=":", color="#CBD5E1")
    vmax4 = max(float(tot_prt.max()), 0.1)
    ax4.set_xlim(0, vmax4 * 1.25)
    for yi, v in enumerate(tot_prt[order4]):
        ax4.text(v + vmax4 * 0.03, yi, f"{v:.2f}", va="center", fontsize=9.2, fontweight="bold")
    ax4.legend(loc="lower right", frameon=True, fontsize=8.8)

    fig2.savefig(out_bars_path, dpi=dpi, facecolor="white")
    plt.close(fig2)


# =============================================================================
# 3. DYNAMIC GRAPHICAL ABSTRACT (POPULATED LIVE WITH USER'S WELLS & WINNERS!)
# =============================================================================
def render_dynamic_graphical_abstract(pipeline_res, corr_mat, out_path, dpi=300):
    fig_w, fig_h = 16.5, 9.5
    aspect = fig_h / fig_w
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor="#F4F7FB")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#F4F7FB")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    def _box(x, y, w, h, fc="#FFFFFF", ec="#CBD5E1", lw=1.2, r=0.010, shadow=False, z=2):
        if shadow:
            ax.add_patch(FancyBboxPatch((x + 0.0025, y - 0.0035), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                        fc="#DCE4EF", ec="none", alpha=0.65, zorder=z - 1))
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    fc=fc, ec=ec, linewidth=lw, zorder=z))

    def _hdr(x, y, w, h, num, txt, bg):
        _box(x, y, w, h, fc=bg, ec=bg, lw=0.8, r=0.008, z=5)
        cx, cy = x + 0.0155, y + h / 2
        ax.add_patch(patches.Ellipse((cx, cy), 2 * 0.0145 * aspect, 2 * 0.0145, fc="#FFFFFF", ec="none", zorder=6))
        ax.text(cx, cy, num, ha="center", va="center", fontsize=10, fontweight="bold", color=bg, zorder=7)
        ax.text(x + 0.030, cy, txt, ha="left", va="center", fontsize=9.5, fontweight="bold", color="#FFFFFF", zorder=7)

    _box(0.005, 0.008, 0.990, 0.984, fc="#F4F7FB", ec="#1E293B", lw=2.0, r=0.012, z=0)
    _box(0.015, 0.880, 0.970, 0.100, fc="#0B1F3A", ec="#0B1F3A", r=0.010, z=2)
    ax.add_patch(patches.Rectangle((0.022, 0.880), 0.320, 0.0065, fc="#3B82F6", zorder=4))
    ax.add_patch(patches.Rectangle((0.342, 0.880), 0.320, 0.0065, fc="#14B8A6", zorder=4))
    ax.add_patch(patches.Rectangle((0.662, 0.880), 0.316, 0.0065, fc="#F59E0B", zorder=4))

    wells_dict = pipeline_res["prepared_wells"]
    n_wells = len(wells_dict)
    w_test = pipeline_res["prepared_eval"][pipeline_res["test_id"]]
    w_train = pipeline_res["prepared_eval"][pipeline_res["train_ids"][0]]
    win_s = pipeline_res["winners"]["sonic"]
    win_p = pipeline_res["winners"]["permeability"]
    win_r = pipeline_res["winners"]["rock_types"]

    ax.text(0.032, 0.946, "Property-Specific Machine Learning for Integrated Reservoir Characterization",
            ha="left", va="center", fontsize=18.2, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.text(0.032, 0.908,
            f"Automated Multi-Well Analysis ({n_wells} Computed Well{'s' if n_wells != 1 else ''})   |   "
            f"Train: {w_train['well_name']}   |   Validation / Selection: {w_test['well_name']}",
            ha="left", va="center", fontsize=9.4, color="#BAE6FD", zorder=5)
    _box(0.840, 0.916, 0.132, 0.044, fc="#163A63", ec="#38BDF8", lw=1.2, r=0.008, z=5)
    ax.text(0.906, 0.938, "GRAPHICAL ABSTRACT", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#E0F2FE", zorder=6)

    # Column 1: Data & Petrophysics
    c1_x, c1_w = 0.016, 0.222
    _box(c1_x, 0.125, c1_w, 0.735, shadow=True)
    _hdr(c1_x + 0.006, 0.812, c1_w - 0.012, 0.042, "1", f"DATA & PETROPHYSICS ({n_wells}W)", "#12345B")

    _box(c1_x + 0.008, 0.672, c1_w - 0.016, 0.128, fc="#F8FAFC", r=0.007, z=3)
    ax.text(c1_x + c1_w/2, 0.785, f"Detected & Selected Wells ({n_wells})", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0B1F3A", zorder=4)
    shown_wells = list(wells_dict.values())[:4]
    slot_w = (c1_w - 0.028) / max(len(shown_wells), 1)
    for idx, sw in enumerate(shown_wells):
        role = pipeline_res["roles"].get(sw["well_id"], "single")
        ec_c = "#1D4ED8" if role == "train" else ("#0D9488" if role == "blind_test" else "#D97706")
        fc_c = "#DBEAFE" if role == "train" else ("#CCFBF1" if role == "blind_test" else "#FEF3C7")
        wx = c1_x + 0.014 + idx * slot_w
        _box(wx, 0.684, slot_w - 0.004, 0.084, fc=fc_c, ec=ec_c, lw=1.0, r=0.005, z=4)
        clean_nm = sw["well_name"].replace("15/9-", "").lstrip("/_- ")
        short_nm = clean_nm[:10] if len(clean_nm) > 10 else clean_nm
        role_disp = {"train": "Train", "blind_test": "Valid.\nSelect", "propagation": "Add'l\nWell", "single_split": "78/22\nSplit"}.get(
            role, role.replace("_", "\n").title()
        )
        ax.text(wx + (slot_w - 0.004)/2, 0.738, short_nm, ha="center", va="center", fontsize=6.3, fontweight="bold", color=ec_c, zorder=5)
        ax.text(wx + (slot_w - 0.004)/2, 0.704, role_disp, ha="center", va="center", fontsize=5.8, color="#1E293B", zorder=5)

    # Mini well log strip from actual Training Well!
    _box(c1_x + 0.008, 0.422, c1_w - 0.016, 0.238, fc="#F8FAFC", r=0.007, z=3)
    ax.text(c1_x + c1_w/2, 0.644, "7 Non-Elastic Input Features", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0B1F3A", zorder=4)
    ax.text(c1_x + c1_w/2, 0.620, "GR, RHOB, NPHI, RT  +  VSH, PHIT, SW", ha="center", va="center", fontsize=6.5, color="#475569", zorder=4)
    ax_wl = fig.add_axes([c1_x + 0.022, 0.436, c1_w - 0.038, 0.156], facecolor="white")
    dn = np.linspace(0, 1, len(w_train["DEPTH"]))
    ax_wl.plot(np.clip(w_train["GR"] / 150.0, 0, 1), dn, color="#15803D", lw=0.9)
    ax_wl.plot(1.0 + np.clip((w_train["LOGRT"] + 0.7) / 3.5, 0, 1), dn, color="#DC2626", lw=0.9)
    ax_wl.plot(2.0 + np.clip((w_train["RHOB"] - 1.75) / 1.1, 0, 1), dn, color="#DC2626", lw=0.85)
    ax_wl.plot(2.0 + np.clip((0.55 - w_train["NPHI"]) / 0.55, 0, 1), dn, color="#2563EB", ls="--", lw=0.85)
    ax_wl.axvline(1.0, color="#94A3B8", lw=0.8); ax_wl.axvline(2.0, color="#94A3B8", lw=0.8)
    ax_wl.set_xlim(0, 3); ax_wl.set_ylim(1, 0); ax_wl.set_xticks([]); ax_wl.set_yticks([])

    # Mini FZI Hist + Mini Corr Heatmap
    _box(c1_x + 0.008, 0.138, c1_w - 0.016, 0.272, fc="#F8FAFC", r=0.007, z=3)
    ax.text(c1_x + c1_w/2, 0.394, "Amaefule (1993) FZI & Correlation", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0B1F3A", zorder=4)
    ax_fzi = fig.add_axes([c1_x + 0.015, 0.220, 0.094, 0.144], facecolor="#FFFDE7")
    edges_m = _fzi_edges(w_train["FZI_PRED"], pipeline_res["fzi_cutoffs"], 28)
    cnt_m, _ = np.histogram(w_train["FZI_PRED"], bins=edges_m)
    cnt_m = cnt_m / max(cnt_m.sum(), 1)
    c1, c2, c3 = pipeline_res["fzi_cutoffs"]
    ctrs_m = 0.5 * (edges_m[:-1] + edges_m[1:])
    cols_m = [PRT_COLORS[1] if c < c1 else (PRT_COLORS[2] if c < c2 else (PRT_COLORS[3] if c < c3 else PRT_COLORS[4])) for c in ctrs_m]
    ax_fzi.bar(edges_m[:-1], cnt_m, width=np.diff(edges_m), align="edge", color=cols_m)
    ax_fzi2 = ax_fzi.twinx()
    ax_fzi2.plot(edges_m[1:], np.cumsum(cnt_m), color="#0F172A", lw=1.4)
    ax_fzi.set_xscale("log"); ax_fzi.set_xticks([]); ax_fzi.set_yticks([]); ax_fzi2.set_yticks([])
    ax_fzi.set_title("FZI + CDF", fontsize=7.0, fontweight="bold", pad=2)

    ax_cm = fig.add_axes([c1_x + 0.123, 0.220, 0.084, 0.144], facecolor="white")
    idx6 = [0, 1, 2, 5, 7, 9]
    sub6 = corr_mat[np.ix_(idx6, idx6)]
    m6 = np.ma.masked_where(np.triu(np.ones((6, 6), dtype=bool), k=1), sub6)
    ax_cm.imshow(m6, cmap="RdBu_r", vmin=-1, vmax=1)
    ax_cm.set_xticks(range(6)); ax_cm.set_xticklabels(["GR", "RH", "NP", "PH", "DT", "K"], fontsize=5.2, fontweight="bold")
    ax_cm.set_yticks(range(6)); ax_cm.set_yticklabels(["GR", "RH", "NP", "PH", "DT", "K"], fontsize=5.2, fontweight="bold")
    ax_cm.tick_params(length=0)
    ax_cm.set_title("Corr. (r)", fontsize=7.0, fontweight="bold", pad=2)

    for pi, (plab, pcol) in enumerate([("PRT 1: Poor", PRT_COLORS[1]), ("PRT 2: Moderate", PRT_COLORS[2]),
                                       ("PRT 3: Good", PRT_COLORS[3]), ("PRT 4: Excellent", PRT_COLORS[4])]):
        px = c1_x + 0.014 + (pi % 2) * 0.098
        py = 0.180 if pi < 2 else 0.152
        ax.add_patch(patches.Rectangle((px, py - 0.007), 0.011, 0.015, fc=pcol, ec="#1E293B", lw=0.5, zorder=5))
        ax.text(px + 0.015, py + 0.001, plab, ha="left", va="center", fontsize=6.3, fontweight="bold", color="#1E293B", zorder=5)

    # Column 2: Pure-NumPy Benchmark Suite (8 Models)
    c2_x, c2_w = 0.254, 0.236
    _box(c2_x, 0.125, c2_w, 0.735, shadow=True)
    _hdr(c2_x + 0.006, 0.812, c2_w - 0.012, 0.042, "2", "NUMPY MODEL SUITE (8 MODELS)", "#1D4ED8")

    _box(c2_x + 0.009, 0.610, c2_w - 0.018, 0.188, fc="#EFF6FF", ec="#93C5FD", r=0.008, z=3)
    ax.text(c2_x + 0.020, 0.775, "Tree Ensembles (Pure NumPy)", fontsize=8.6, fontweight="bold", color="#1D4ED8", zorder=5)
    ax.text(c2_x + 0.022, 0.735, "• NumPy Random Forest: Unshrunk CART", fontsize=7.1, fontweight="bold", color="#1E293B", zorder=5)
    ax.text(c2_x + 0.022, 0.695, "• NumPy Boosted Trees: 2nd-order L2 reg.", fontsize=7.1, fontweight="bold", color="#1E293B", zorder=5)
    ax.text(c2_x + 0.022, 0.645, "Point-wise depth tabular learning", fontsize=6.8, style="italic", color="#1D4ED8", zorder=5)

    _box(c2_x + 0.009, 0.376, c2_w - 0.018, 0.218, fc="#F0FDFA", ec="#5EEAD4", r=0.008, z=3)
    ax.text(c2_x + 0.020, 0.572, "Depth-Window MLPs (5 Fixed-Window Nets)", fontsize=8.3, fontweight="bold", color="#0F766E", zorder=5)
    for di, dl_t in enumerate([
        "• Bidirectional Exp-Window MLP (L=15)",
        "• Dot-Product Attention Window MLP",
        "• Smoothed & Multi-Scale Filter MLPs",
        "• Multi-Task MLP: Shared 4-target head",
    ]):
        ax.text(c2_x + 0.022, 0.532 - di * 0.036, dl_t, fontsize=6.9, fontweight="bold", color="#1E293B", zorder=5)

    _box(c2_x + 0.009, 0.138, c2_w - 0.018, 0.222, fc="#FFFBEB", ec="#FCD34D", r=0.008, z=3)
    ax.text(c2_x + 0.020, 0.338, "Physics-Constrained MLP (PIML — SI m/s)", fontsize=8.3, fontweight="bold", color="#B45309", zorder=5)
    a_cal = pipeline_res["gardner_coefficient"]
    ax.text(c2_x + 0.022, 0.296, f"• Gardner ρb = {a_cal:.4f} (304,800/DTCO)⁰·²⁵", fontsize=6.9, color="#1E293B", zorder=5)
    ax.text(c2_x + 0.022, 0.258, "• Greenberg–Castagna sand/shale Hill mean", fontsize=6.9, color="#1E293B", zorder=5)
    ax.text(c2_x + 0.022, 0.220, "• Post-pred. proj.: DTSM ≥ √2·DTCO (ν ≥ 0)", fontsize=6.9, color="#1E293B", zorder=5)
    _box(c2_x + 0.022, 0.154, c2_w - 0.044, 0.040, fc="#FEF3C7", ec="#D97706", r=0.005, z=5)
    ax.text(c2_x + c2_w/2, 0.174, f"{pipeline_res['piml_violations']:.2f}% ν < 0 (enforced)", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#92400E", zorder=6)

    # Column 3: Dynamic Validation / Selection Benchmarks
    c3_x, c3_w = 0.506, 0.270
    _box(c3_x, 0.125, c3_w, 0.735, shadow=True)
    _hdr(c3_x + 0.006, 0.812, c3_w - 0.012, 0.042, "3", "VALIDATION BENCHMARK", "#0F766E")

    short_m = {
        "NumPy Gradient Boosted Trees": "NumPy GBT",
        "NumPy Random Forest": "NumPy RF",
        "MLP (Bidirectional Exp. Window)": "Exp-Win MLP",
        "MLP (Dot-Product Attention Window)": "Attn-Win MLP",
        "Multi-Task MLP (Attention Window)": "Multi-Task MLP",
        "MLP (Smoothed Depth Window)": "Smoothed MLP",
        "MLP (Multi-Scale Rolling Filter)": "Multi-Scale MLP",
        "Physics-Constrained MLP (PIML)": "PIML MLP",
    }
    def _sm(m):
        return short_m.get(m, m[:14])

    # 3A: Top-4 Sonic Models (labeled DTCO & DTSM series, preserving any negative R2)
    _box(c3_x + 0.008, 0.580, c3_w - 0.016, 0.220, fc="#F8FAFC", ec="#BFDBFE", r=0.007, z=3)
    ax.text(c3_x + 0.015, 0.783, f"A. Sonic Best: {_sm(win_s['model'])}", fontsize=7.8, fontweight="bold", color="#0B1F3A", zorder=4)
    s_top = sorted(pipeline_res["benchmarks"]["sonic"], key=lambda r: r["mean_R2"])[-4:]
    ax_s = fig.add_axes([c3_x + 0.080, 0.608, c3_w - 0.098, 0.150], facecolor="white")
    ys = np.arange(len(s_top))
    ax_s.barh(ys + 0.18, [r["DTCO_R2"] for r in s_top], height=0.34, color="#2563EB", label="DTCO R²")
    ax_s.barh(ys - 0.18, [r["DTSM_R2"] for r in s_top], height=0.34, color="#0D9488", label="DTSM R²")
    ax_s.set_yticks(ys); ax_s.set_yticklabels([_sm(r["model"]) for r in s_top], fontsize=6.3, fontweight="bold")
    s_min = min(min(r["DTCO_R2"], r["DTSM_R2"]) for r in s_top)
    s_lo = min(0.0, s_min - 0.08) if s_min < 0.08 else max(0.0, s_min - 0.12)
    if s_lo < 0.0:
        ax_s.axvline(0.0, color="#64748B", lw=0.8, ls="--")
    ax_s.set_xlim(s_lo, 1.08)
    ax_s.legend(loc="lower right", fontsize=5.3, frameon=True, facecolor="white", framealpha=0.92, borderpad=0.22)
    ax_s.tick_params(labelsize=6.2); ax_s.spines["top"].set_visible(False); ax_s.spines["right"].set_visible(False)

    # 3B: Top-4 Permeability Models (never clipping negative R2 bars!)
    _box(c3_x + 0.008, 0.356, c3_w - 0.016, 0.210, fc="#F8FAFC", ec="#99F6E4", r=0.007, z=3)
    ax.text(c3_x + 0.015, 0.548, f"B. Perm Best: {_sm(win_p['model'])}", fontsize=7.8, fontweight="bold", color="#0B1F3A", zorder=4)
    p_top = sorted(pipeline_res["benchmarks"]["permeability"], key=lambda r: r["R2"])[-4:]
    ax_p = fig.add_axes([c3_x + 0.080, 0.384, c3_w - 0.098, 0.142], facecolor="white")
    yp = np.arange(len(p_top))
    p_vals = [r["R2"] for r in p_top]
    ax_p.barh(yp, p_vals, height=0.56, color="#0D9488")
    ax_p.set_yticks(yp); ax_p.set_yticklabels([_sm(r["model"]) for r in p_top], fontsize=6.3, fontweight="bold")
    p_min, p_max = min(p_vals), max(p_vals)
    p_lo = min(0.0, p_min - 0.06) if p_min < 0.08 else max(0.0, p_min - 0.12)
    p_hi = max(1.05, p_max + 0.08) if p_max > 0.5 else max(0.22, p_max + 0.06)
    if p_lo < 0.0:
        ax_p.axvline(0.0, color="#64748B", lw=0.8, ls="--")
    ax_p.set_xlim(p_lo, p_hi)
    ax_p.tick_params(labelsize=6.2); ax_p.spines["top"].set_visible(False); ax_p.spines["right"].set_visible(False)

    # 3C: Top-4 Reference Rock Type Models
    _box(c3_x + 0.008, 0.138, c3_w - 0.016, 0.204, fc="#F8FAFC", ec="#DDD6FE", r=0.007, z=3)
    diag = pipeline_res.get("prt_diagnostics") or {}
    prt_hdr_extra = f" (Plug {diag['plug_acc_pct']:.1f}%)" if diag.get("plug_acc_pct") is not None else ""
    ax.text(c3_x + 0.015, 0.325, f"C. PRT_REF: {_sm(win_r['model'])}{prt_hdr_extra}", fontsize=7.5, fontweight="bold", color="#0B1F3A", zorder=4)
    r_top = sorted(pipeline_res["benchmarks"]["rock_types"], key=lambda r: r["Accuracy"])[-4:]
    ax_r = fig.add_axes([c3_x + 0.080, 0.168, c3_w - 0.098, 0.135], facecolor="white")
    yr = np.arange(len(r_top))
    ax_r.barh(yr, [r["Accuracy"] for r in r_top], height=0.56, color="#6D28D9")
    ax_r.set_yticks(yr); ax_r.set_yticklabels([_sm(r["model"]) for r in r_top], fontsize=6.3, fontweight="bold")
    ax_r.set_xlim(max(40.0, min(r["Accuracy"] for r in r_top) - 8.0), 102.0)
    ax_r.tick_params(labelsize=6.2); ax_r.spines["top"].set_visible(False); ax_r.spines["right"].set_visible(False)

    # Column 4: Boosted Trees SHAP & Field Propagation
    c4_x, c4_w = 0.792, 0.192
    _box(c4_x, 0.125, c4_w, 0.735, shadow=True)
    _hdr(c4_x + 0.006, 0.812, c4_w - 0.012, 0.042, "4", "GBT SHAP & DEPLOY", "#6D28D9")

    _box(c4_x + 0.008, 0.456, c4_w - 0.016, 0.344, fc="#F5F3FF", ec="#C4B5FD", r=0.007, z=3)
    ax.text(c4_x + c4_w/2, 0.782, "Boosted Trees SHAP Drivers", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#4C1D95", zorder=4)
    if pipeline_res.get("shap"):
        feats = pipeline_res["shap"]["features"]
        sh_labels, sh_vals, sh_cols = [], [], []
        for key, pref, col in [("PRT", "PRT", "#6D28D9"), ("PERM", "Perm", "#0D9488"), ("DTCO", "Sonic", "#1D4ED8")]:
            m_arr = np.array(pipeline_res["shap"][key]["mean_abs"])
            top3 = np.argsort(m_arr)[-3:]
            mx = max(float(m_arr.max()), 1e-6)
            for fi in top3:
                sh_labels.append(f"{pref}: {feats[fi]}")
                sh_vals.append(float(m_arr[fi]) / mx)
                sh_cols.append(col)
        ax_sh = fig.add_axes([c4_x + 0.066, 0.492, c4_w - 0.082, 0.262], facecolor="white")
        ysh = np.array([0, 1, 2, 3.4, 4.4, 5.4, 6.8, 7.8, 8.8])
        ax_sh.barh(ysh, sh_vals, height=0.66, color=sh_cols)
        ax_sh.set_yticks(ysh); ax_sh.set_yticklabels(sh_labels, fontsize=6.2, fontweight="bold")
        ax_sh.set_xlim(0, 1.15); ax_sh.tick_params(labelsize=6.0)
        ax_sh.spines["top"].set_visible(False); ax_sh.spines["right"].set_visible(False)

    # Propagation track preview
    _box(c4_x + 0.008, 0.138, c4_w - 0.016, 0.304, fc="#F8FAFC", r=0.007, z=3)
    w_disp = wells_dict[pipeline_res["prop_ids"][0]] if pipeline_res["prop_ids"] else w_test
    ax.text(c4_x + c4_w/2, 0.422, f"Output Tracks ({w_disp['well_name'][:14]})", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0B1F3A", zorder=4)
    ax_pr = fig.add_axes([c4_x + 0.018, 0.175, c4_w - 0.036, 0.220], facecolor="white")
    dp_n = np.linspace(0, 1, len(w_disp["DEPTH"]))
    ax_pr.plot(np.clip((140 - w_disp["DTCO_PRED"]) / 90, 0, 1), dp_n, color="#1D4ED8", lw=1.0)
    ax_pr.plot(1 + np.clip((240 - w_disp["DTSM_PRED"]) / 160, 0, 1), dp_n, color="#7C3AED", lw=1.0)
    ax_pr.plot(2 + np.clip((w_disp["LOGK_PRED"] + 2) / 6, 0, 1), dp_n, color="#0D9488", lw=1.0)
    cmap_p = ListedColormap([PRT_COLORS[1], PRT_COLORS[2], PRT_COLORS[3], PRT_COLORS[4]])
    ax_pr.imshow(w_disp["PRT_PRED"][:, np.newaxis], aspect="auto", cmap=cmap_p, vmin=1, vmax=4,
                 extent=[3, 4, 1, 0], interpolation="nearest")
    for xd in [1, 2, 3]:
        ax_pr.axvline(xd, color="#94A3B8", lw=0.8)
    ax_pr.set_xlim(0, 4); ax_pr.set_ylim(1, 0); ax_pr.set_xticks([]); ax_pr.set_yticks([])

    for x0, x1 in [(c1_x + c1_w + 0.001, c2_x - 0.001), (c2_x + c2_w + 0.001, c3_x - 0.001), (c3_x + c3_w + 0.001, c4_x - 0.001)]:
        ax.add_patch(FancyArrowPatch((x0, 0.495), (x1, 0.495), arrowstyle="-|>,head_length=7,head_width=5", lw=2.2, color="#1D4ED8", zorder=10))

    # Footer Ribbon
    _box(0.016, 0.020, 0.968, 0.090, fc="#0B1F3A", ec="#0B1F3A", r=0.009, z=3)
    _box(0.026, 0.043, 0.100, 0.044, fc="#F59E0B", ec="#F59E0B", r=0.006, z=4)
    ax.text(0.076, 0.065, "KEY FINDING", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0B1F3A", zorder=5)
    ax.text(0.138, 0.086, "Highest validation scores by target and the PIML constraint check",
            ha="left", va="center", fontsize=9.1, fontweight="bold", color="#FFFFFF", zorder=5)

    pills = [
        (f"Sonic: {_sm(win_s['model'])}", f"DTCO R²={win_s['DTCO_R2']:.3f} | DTSM R²={win_s['DTSM_R2']:.3f}", "#3B82F6"),
        (f"Perm: {_sm(win_p['model'])}", f"R²={win_p['R2']:.3f} | Med {win_p.get('Median_Factor', 1.0):.2f}×", "#14B8A6"),
        (f"PRT_REF: {_sm(win_r['model'])}", f"Ref={win_r['Accuracy']:.1f}% | κ={win_r['Kappa']:.3f}", "#8B5CF6"),
        ("PIML Constraint", f"{pipeline_res['piml_violations']:.2f}% ν < 0 (enforced)", "#F59E0B"),
    ]
    for (pt, ps, pc), px, pw in zip(pills, [0.138, 0.360, 0.582, 0.804], [0.212, 0.212, 0.212, 0.170]):
        _box(px, 0.028, pw, 0.044, fc="#162D4C", ec=pc, lw=1.3, r=0.006, z=4)
        ax.text(px + pw/2, 0.057, pt, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#FFFFFF", zorder=5)
        ax.text(px + pw/2, 0.038, ps, ha="center", va="center", fontsize=6.6, color="#BAE6FD", zorder=5)

    fig.savefig(out_path, dpi=dpi, facecolor="#F4F7FB", edgecolor="none")
    plt.close(fig)


# =============================================================================
# 4. MASTER FIGURE GENERATION COORDINATOR
# =============================================================================
def generate_all_figures(pipeline_res, fig_dir, dpi=260, progress_cb=None):
    os.makedirs(fig_dir, exist_ok=True)
    manifest = []

    def _add(fid, cat, title, caption, fname, well_id=None):
        manifest.append({
            "id": fid,
            "category": cat,
            "title": title,
            "caption": caption,
            "filename": fname,
            "url": f"/api/runs/{{run_id}}/figures/{fname}",
            "well_id": well_id,
        })

    wells = pipeline_res["prepared_wells"]
    w_train = pipeline_res["prepared_eval"][pipeline_res["train_ids"][0]]
    w_test  = pipeline_res["prepared_eval"][pipeline_res["test_id"]]

    if progress_cb:
        progress_cb(87, "Rendering Techlog Wireline QC & Petrophysical Interpretation plots for selected wells...")

    # 1. Per-Well Basic QC & 10-Track Petrophysics
    for wid, pw in wells.items():
        qc_fn = f"well_qc_{wid}.png"
        render_techlog_plot(pw, ["GR", "MD", "RES", "NUC", "SONIC", "POR", "PERM"],
                            os.path.join(fig_dir, qc_fn),
                            f"Well: {pw['well_name']} — Quality-Controlled Wireline & Core Logs",
                            fig_w=11.0, fig_h=7.3, dpi=dpi)
        _add(f"qc_{wid}", "techlog_qc", f"Basic Wireline Log QC — {pw['well_name']}",
             f"7-track Techlog quality-control display ({pw['zone_top']:.1f}–{pw['zone_bot']:.1f} {pw['depth_unit']}).",
             qc_fn, well_id=wid)

        ip_fn = f"petrophysics_interp_{wid}.png"
        render_techlog_plot(pw, ["GR", "MD", "RES", "NUC", "SONIC", "VSH", "POR", "SW", "FZI", "PRT_ACT"],
                            os.path.join(fig_dir, ip_fn),
                            f"Well: {pw['well_name']} — Deterministic Petrophysics & FZI Hydraulic Rock Typing",
                            fig_w=13.6, fig_h=7.5, dpi=dpi)
        _add(f"interp_{wid}", "techlog_qc", f"Petrophysical Evaluation & FZI Rock Typing — {pw['well_name']}",
             "10-track deterministic VSH, PHIT, SW, continuous FZI (µm), and PRT 1–4 classification.",
             ip_fn, well_id=wid)

    if progress_cb:
        progress_cb(91, "Rendering EDA matrices (FZI Histogram, Correlation Heatmap, 9×9 Cross-Plot Matrix)...")

    # 2. EDA Figures
    render_fzi_histogram(w_train, pipeline_res["fzi_cutoffs"], os.path.join(fig_dir, "fzi_histogram.png"), dpi=dpi)
    _add("fzi_hist", "eda", f"Histogram & CDF of FZI_PRED — {w_train['well_name']}",
         "Logarithmic Flow Zone Indicator frequency and cumulative probability thresholds partitioning PRT 1–4.",
         "fzi_histogram.png")

    corr_mat = render_correlation_heatmap(w_train, os.path.join(fig_dir, "correlation_heatmap.png"), dpi=dpi)
    _add("corr_heatmap", "eda", f"11×11 Pearson Correlation Matrix Heatmap — {w_train['well_name']}",
         "Lower-triangular linear correlation matrix highlighting multicollinearity and target-feature couplings.",
         "correlation_heatmap.png")

    render_crossplot_matrix(w_train, os.path.join(fig_dir, "crossplot_matrix.png"), dpi=min(dpi, 220))
    _add("crossplot_mat", "eda", f"9×9 Multi-Log Pairwise Cross-Plot Matrix — {w_train['well_name']}",
         "Diagonal marginal histograms and off-diagonal scatter clouds colored by hydraulic rock type (PRT 1–4).",
         "crossplot_matrix.png")

    if progress_cb:
        progress_cb(94, "Rendering Sonic, PIML Physics, Permeability, Rock Type & Confusion Matrix charts...")

    # 3. Sonic & PIML Figures
    render_sonic_benchmarks(pipeline_res["benchmarks"]["sonic"], w_test,
                            os.path.join(fig_dir, "sonic_benchmark_bars.png"),
                            os.path.join(fig_dir, "sonic_parity_crossplot.png"), dpi=dpi)
    _add("sonic_bars", "sonic", "Sonic Log (DTCO & DTSM) 8-Model Benchmark",
         f"Blind-test R², RMSE, and MAE across Classical ML, Deep Learning, and PIML on {w_test['well_name']}.",
         "sonic_benchmark_bars.png")
    _add("sonic_parity", "sonic", f"Reference vs. Predicted Sonic Parity — {w_test['well_name']}",
         f"1:1 parity cross-plot for best sonic architecture ({pipeline_res['winners']['sonic']['model']}).",
         "sonic_parity_crossplot.png")

    render_techlog_plot(w_test, ["GR", "MD", "RES", "NUC", "SONIC_DTCO", "SONIC_DTSM", "SONIC_ERR"],
                        os.path.join(fig_dir, "sonic_blind_overlay.png"),
                        f"Well: {w_test['well_name']} (Validation / Selection — Reference vs. Predicted Sonic & Residuals)",
                        fig_w=11.4, fig_h=7.4, dpi=dpi)
    _add("sonic_overlay", "sonic", f"Techlog Sonic Prediction Overlay & Residuals — {w_test['well_name']}",
         "Measured curves are overlaid where available. Residuals use synthetic reference curves where measurements are absent.",
         "sonic_blind_overlay.png")

    render_piml_compliance(w_test, os.path.join(fig_dir, "piml_compliance.png"), dpi=dpi,
                           gardner_coefficient=pipeline_res["gardner_coefficient"])
    _add("piml_phys", "sonic", "PIML SI Rock-Physics & Elastodynamic Compliance",
         f"Calibrated Gardner and Greenberg–Castagna in m/s. PIML predicted ν < 0 at {pipeline_res['piml_violations']:.2f}% of samples.",
         "piml_compliance.png")

    # 4. Permeability Figures
    render_permeability_benchmarks(pipeline_res["benchmarks"]["permeability"], w_test,
                                   pipeline_res["perm_eval_idx"], pipeline_res["perm_evaluated_on_core"],
                                   os.path.join(fig_dir, "perm_benchmark_bars.png"),
                                   os.path.join(fig_dir, "perm_parity_crossplot.png"), dpi=dpi)
    _add("perm_bars", "permeability", "Permeability log₁₀(K) 8-Model Benchmark",
         f"Blind-test R², RMSE (log₁₀ mD), and MAE (log₁₀ mD) across all 8 architectures on {w_test['well_name']}.",
         "perm_benchmark_bars.png")
    _add("perm_parity", "permeability", f"Permeability Parity Cross-Plot — {w_test['well_name']}",
         f"Best-model ({pipeline_res['winners']['permeability']['model']}) log–log cross-plot colored by PRT 1–4.",
         "perm_parity_crossplot.png")

    render_techlog_plot(w_test, ["GR", "MD", "RES", "NUC", "SONIC", "POR", "PERM"],
                        os.path.join(fig_dir, "perm_blind_log.png"),
                        f"Well: {w_test['well_name']} — Core vs. Predicted Permeability Track Comparison",
                        fig_w=11.2, fig_h=7.4, dpi=dpi)
    _add("perm_log", "permeability", f"Techlog Permeability Log Comparison — {w_test['well_name']}",
         "Continuous predicted permeability curve (Track 7, red) overlaid against core permeability plugs (blue).",
         "perm_blind_log.png")

    # 5. Hydraulic Rock Types (PRT_REF 1-4) Figures
    render_prt_confusion_matrix(pipeline_res["winners"]["rock_types"], w_test,
                                os.path.join(fig_dir, "prt_confusion_matrix.png"), dpi=dpi,
                                prt_diagnostics=pipeline_res.get("prt_diagnostics"))
    _add("prt_cm", "rock_types", f"Reference Rock Type (PRT_REF) Confusion Matrix — {w_test['well_name']}",
         f"Row-normalized agreement matrix against calculated reference classes PRT_REF ({pipeline_res['winners']['rock_types']['model']}).",
         "prt_confusion_matrix.png")

    render_techlog_plot(w_test, ["GR", "MD", "RES", "NUC", "SONIC", "VSH", "POR", "SW", "FZI", "PRT_ACT", "PRT_PRED"],
                        os.path.join(fig_dir, "prt_blind_log.png"),
                        f"Well: {w_test['well_name']} — Reference PRT_REF (Track 10) vs. Predicted PRT_PRED (Track 11)",
                        fig_w=14.4, fig_h=7.5, dpi=dpi)
    _add("prt_log", "rock_types", f"Techlog PRT_REF vs. PRT_PRED Comparison — {w_test['well_name']}",
         "11-track petrophysical display comparing FZI-derived reference classes PRT_REF (Track 10) and predicted PRT_PRED (Track 11).",
         "prt_blind_log.png")

    if progress_cb:
        progress_cb(97, "Rendering Boosted Trees SHAP charts, Field Propagation panels, and Graphical Abstract...")

    # 6. SHAP Figures (explaining NumPy Gradient Boosted Trees)
    if pipeline_res.get("shap") is not None:
        render_shap_suite(pipeline_res["shap"],
                          os.path.join(fig_dir, "shap_beeswarm_4targets.png"),
                          os.path.join(fig_dir, "shap_global_bars.png"), dpi=dpi)
        _add("shap_bee", "shap", "NumPy Gradient Boosted Trees 4-Target SHAP Beeswarm",
             "Boosted Trees feature contributions for DTCO, DTSM, log₁₀(K), and PRT_REF 4 versus other classes.",
             "shap_beeswarm_4targets.png")
        _add("shap_bars", "shap", "NumPy Gradient Boosted Trees Mean |SHAP| Importance",
             "Comparative ranking of the 7 non-elastic inputs in the NumPy Gradient Boosted Trees models.",
             "shap_global_bars.png")

    # 7. Field Propagation Techlog Plots (for all propagation wells, or Blind Well deployment view)
    prop_targets = pipeline_res["prop_ids"] if pipeline_res["prop_ids"] else [list(wells.keys())[-1]]
    for pid in prop_targets:
        pw = wells.get(pid) or pipeline_res["prepared_eval"].get(pid)
        if pw is None:
            continue
        pfn = f"propagation_{pid}.png"
        render_techlog_plot(pw, ["GR", "MD", "RES", "NUC", "SONIC_DTCO", "SONIC_DTSM", "POR", "PERM", "PRT_PRED"],
                            os.path.join(fig_dir, pfn),
                            f"Well: {pw['well_name']} — Property-Specific AI Field Propagation",
                            fig_w=13.2, fig_h=7.5, dpi=dpi)
        _add(f"prop_{pid}", "propagation", f"AI Property Propagation — {pw['well_name']}",
             "Continuous synthetic DTCO (Track 5), DTSM (Track 6), PHIT (Track 7), Permeability (Track 8), and PRT 1–4 (Track 9).",
             pfn, well_id=pid)

    # 8. Dynamic Publication Graphical Abstract (inserted at index 0 of manifest!)
    render_dynamic_graphical_abstract(pipeline_res, corr_mat, os.path.join(fig_dir, "graphical_abstract.png"), dpi=max(dpi, 300))
    manifest.insert(0, {
        "id": "graphical_abstract",
        "category": "overview",
        "title": "Auto-Generated Publication Graphical Abstract",
        "caption": "4-stage visual synthesis dynamically populated with your selected wells, tri-paradigm benchmarks, and SHAP drivers.",
        "filename": "graphical_abstract.png",
        "url": f"/api/runs/{{run_id}}/figures/graphical_abstract.png",
        "well_id": None,
    })

    return manifest
