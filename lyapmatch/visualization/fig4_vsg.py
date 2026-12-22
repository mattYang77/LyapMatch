"""Fig. 4: Lossy VSG certified ROA on the common enlarged box (D = 5)."""

from __future__ import annotations

import csv
from fractions import Fraction
import json
from pathlib import Path
from typing import Any

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np
from scipy import ndimage
import sympy as sp

from lyapmatch.paths import data_dir
from lyapmatch.visualization.style import IEEE_DOUBLE_COL_IN, PALETTE, apply_ieee_style, save_figure, style_axes

_DASH = (0, (3.6, 1.6))
_DOT = (0, (1.0, 1.25))

VSG_STYLES: dict[str, dict[str, Any]] = {
    "LM-DR": {"color": "#C82423", "edge": "#8E1615", "bar_fill": "#C82423", "ls": "-", "lw": 2.1, "zorder": 7.0, "legend": "LM-DR"},
    "LM-DM": {"color": "#2878B5", "edge": "#1B5582", "bar_fill": "#2878B5", "ls": "-", "lw": 1.35, "zorder": 5.2, "legend": "LM-DM"},
    "Luo": {"color": "#B07A00", "edge": "#8A5E00", "bar_fill": "#DDB558", "ls": _DASH, "lw": 1.45, "zorder": 6.4, "legend": "Luo et al."},
    "Costa": {"color": "#2E8B57", "edge": "#1F643D", "bar_fill": "#76B792", "ls": _DASH, "lw": 1.35, "zorder": 5.5, "legend": "Alberto et al."},
    "Strong-Q": {"color": "#5C6BC0", "edge": "#3F4C99", "bar_fill": "#8B95D6", "ls": _DOT, "lw": 1.25, "zorder": 4.4, "legend": "Strong-Q"},
    "ALFD": {"color": "#00897B", "edge": "#005B52", "bar_fill": "#80CBC4", "ls": _DOT, "lw": 1.30, "zorder": 4.2, "legend": "ALFD"},
    "CoNSAL": {"color": "#4A4A4A", "edge": "#3A3A3A", "bar_fill": "#D8DEE4", "ls": _DOT, "lw": 1.15, "zorder": 4.0, "legend": "CoNSAL"},
    "SOS-6": {"color": "#D9822B", "edge": "#B86618", "bar_fill": "#F7E5D0", "hatch": "////", "ls": "-", "lw": 1.0, "zorder": 3.5, "legend": "SOS-4/6"},
    "SOS-4": {"color": "#D9822B", "edge": "#B86618", "bar_fill": "#F7E5D0", "hatch": "////", "ls": "-", "lw": 1.0, "zorder": 3.5, "legend": "SOS-4/6"},
}


def _eq_component_field(F: np.ndarray, iy_eq: int, ix_eq: int) -> np.ndarray:
    inside = F < 0.0
    lbl, _ = ndimage.label(inside)
    eq_lbl = int(lbl[iy_eq, ix_eq])
    comp = lbl == eq_lbl
    return np.where(comp | (F >= 0.0), F, np.abs(F) + 1e-3)


def evaluate_vsg_sections(manifest_rows: list[dict[str, str]], n_grid: int = 441) -> dict[str, np.ndarray]:
    """Evaluate exact 2D sections ``E = E*`` and ``w = 0`` from frozen VSG expressions."""
    delta, E, omega = sp.symbols("delta E omega", real=True)
    eq_d, eq_e, eq_w = 0.1, 1.0, 0.0

    d_b = np.linspace(-3.2, 2.9, n_grid)
    w_b = np.linspace(-4.0, 4.0, n_grid)
    D_b, W_b = np.meshgrid(d_b, w_b)
    id_b = int(np.argmin(np.abs(d_b - eq_d)))
    iw_b = int(np.argmin(np.abs(w_b - eq_w)))

    d_c = np.linspace(-3.2, 2.9, n_grid)
    e_c = np.linspace(0.05, 3.0, n_grid)
    D_c, E_c = np.meshgrid(d_c, e_c)
    id_c = int(np.argmin(np.abs(d_c - eq_d)))
    ie_c = int(np.argmin(np.abs(e_c - eq_e)))

    out: dict[str, np.ndarray] = {"D_b": D_b, "W_b": W_b, "D_c": D_c, "E_c": E_c}
    for row in manifest_rows:
        if str(row.get("in_panel_bc", "")).lower() != "true":
            continue
        key = row["program_key"]
        ex = sp.sympify(row["expression"], locals={"delta": delta, "E": E, "omega": omega}, rational=True)
        fn = sp.lambdify((delta, E, omega), ex, "numpy")
        c_val = float(row["level_float"]) if key == "ALFD" else float(Fraction(row["level_exact"]))
        Fb = np.broadcast_to(np.asarray(fn(D_b, 1.0, W_b), dtype=float), D_b.shape) - c_val
        Fc = np.broadcast_to(np.asarray(fn(D_c, E_c, 0.0), dtype=float), D_c.shape) - c_val
        out[f"{key}_b"] = _eq_component_field(Fb, iw_b, id_b)
        out[f"{key}_c"] = _eq_component_field(Fc, ie_c, id_c)
    return out


def _plot_3d_matplotlib_fallback(ax3d, manifest_rows: list[dict[str, str]]) -> None:
    """Pure-Matplotlib 3D stacked-contour cutaway fallback (zero PyVista dependency)."""
    delta, E, omega = sp.symbols("delta E omega", real=True)
    d_g = np.linspace(-3.0, 2.8, 120)
    e_g = np.linspace(0.1, 2.8, 120)
    D, EE = np.meshgrid(d_g, e_g)
    w_levels = [-2.4, -1.4, -0.6, 0.0, 0.6, 1.4, 2.4]
    by_key = {r["program_key"]: r for r in manifest_rows}
    for key, alpha_l in (("LM-DR", 0.60), ("Luo", 0.50), ("ALFD", 0.45)):
        row = by_key.get(key)
        if row is None:
            continue
        ex = sp.sympify(row["expression"], locals={"delta": delta, "E": E, "omega": omega}, rational=True)
        fn = sp.lambdify((delta, E, omega), ex, "numpy")
        c_val = float(row["level_float"]) if key == "ALFD" else float(Fraction(row["level_exact"]))
        col = VSG_STYLES[key]["color"]
        for wl in w_levels:
            F = np.asarray(fn(D, EE, wl), dtype=float) - c_val
            if np.nanmin(F) < 0:
                ax3d.contour(D, EE, F, levels=[0.0], zdir="z", offset=wl, colors=[col], linewidths=1.0, alpha=alpha_l)
    ax3d.scatter([0.1], [1.0], [0.0], color=PALETTE["ink"], s=25)
    ax3d.set_xlim(-3.2, 2.9)
    ax3d.set_ylim(0.05, 3.0)
    ax3d.set_zlim(-4.0, 4.0)
    ax3d.set_xlabel(r"$\delta$ (rad)", labelpad=2)
    ax3d.set_ylabel(r"$E$ (p.u.)", labelpad=2)
    ax3d.set_zlabel(r"$\omega$", labelpad=1)
    ax3d.view_init(elev=22, azim=-52)


def plot_fig4_vsg(
    *,
    manifest_path: Path | None = None,
    use_prerendered_3d: bool = True,
    n_grid: int = 441,
    out_dir: Path | None = None,
) -> plt.Figure:
    """Reproduce the lossy VSG 9-method figure (IEEE double-column layout, ``D = 5``)."""
    apply_ieee_style(base_font_size=8.8)
    m_path = manifest_path or (data_dir() / "vsg" / "fig3_manifest.csv")
    with m_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    sec = evaluate_vsg_sections(rows, n_grid=n_grid)
    ink = PALETTE["ink"]
    spine = PALETTE["spine"]

    fig = plt.figure(figsize=(IEEE_DOUBLE_COL_IN * 1.18, 5.40))
    gs_top = fig.add_gridspec(1, 3, left=0.02, right=0.985, top=0.865, bottom=0.515, wspace=0.28, width_ratios=[43, 28.5, 28.5])
    gs_bot = fig.add_gridspec(1, 1, left=0.148, right=0.985, top=0.410, bottom=0.085)

    render_dir = data_dir() / "vsg" / "render_3d"
    cutaway_png = render_dir / "fig3_bigbox_cutaway.png"
    anchors_json = render_dir / "fig3_bigbox_anchors.json"

    if use_prerendered_3d and cutaway_png.exists() and anchors_json.exists():
        ax3d = fig.add_subplot(gs_top[0])
        img = mpimg.imread(cutaway_png)
        anc = json.loads(anchors_json.read_text(encoding="utf-8"))
        ax3d.imshow(img, extent=[0.0, 1.0, 0.0, 1.0], origin="upper", aspect="equal", interpolation="lanczos")
        ax3d.set_xlim(0.0, 1.0)
        ax3d.set_ylim(0.0, 1.0)
        ax3d.axis("off")
        for t in anc["delta_ticks"]:
            ax3d.text(t["pos"][0], t["pos"][1], t["label"], ha="center", va="top", fontsize=7.6, color=spine)
        for t in anc["E_ticks"]:
            ax3d.text(t["pos"][0], t["pos"][1], t["label"], ha="left", va="top", fontsize=7.6, color=spine)
        for t in anc["w_ticks"]:
            ax3d.text(t["pos"][0], t["pos"][1], t["label"], ha="left", va="center", fontsize=7.6, color=spine)
        ud, vd = anc["delta_label"]
        ax3d.text(ud, vd - 0.01, r"$\delta$ (rad)", ha="center", va="top", fontsize=8.4, color=ink, fontweight="bold")
        ue, ve = anc["E_label"]
        ax3d.text(ue + 0.01, ve - 0.02, r"$E$ (p.u.)", ha="left", va="top", fontsize=8.4, color=ink, fontweight="bold")
        uw, vw = anc["w_label"]
        ax3d.text(uw + 0.015, vw, r"$\omega$", ha="left", va="center", fontsize=8.8, color=ink, fontweight="bold")
        for k_pt, txt, col, xytext, ha in (
            ("lbl_lmdr", "LM-DR", VSG_STYLES["LM-DR"]["color"], (0.04, 0.87), "left"),
            ("lbl_luo", "Luo et al.", VSG_STYLES["Luo"]["edge"], (0.02, 0.25), "left"),
        ):
            if k_pt in anc:
                u, v = anc[k_pt]
                ax3d.annotate(
                    txt, xy=(u, v), xytext=xytext, ha=ha, va="center", fontsize=8.2, color=col, fontweight="bold",
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=0.85, shrinkA=1, shrinkB=2, mutation_scale=6.8),
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
                )
    else:
        ax3d = fig.add_subplot(gs_top[0], projection="3d")
        _plot_3d_matplotlib_fallback(ax3d, rows)
    ax3d.set_title("(a) Certified sets in 3D", loc="left", pad=4.5, fontsize=9.4, fontweight="bold", color=ink)

    ax_b = fig.add_subplot(gs_top[1])
    ax_c = fig.add_subplot(gs_top[2])
    for ax_s in (ax_b, ax_c):
        style_axes(ax_s, gx=True, gy=True)

    ax_b.contourf(sec["D_b"], sec["W_b"], sec["LM-DR_b"], levels=[-1e9, 0.0], colors=[VSG_STYLES["LM-DR"]["color"]], alpha=0.09, zorder=2.2)
    ax_c.contourf(sec["D_c"], sec["E_c"], sec["LM-DR_c"], levels=[-1e9, 0.0], colors=[VSG_STYLES["LM-DR"]["color"]], alpha=0.09, zorder=2.2)

    for key in ("CoNSAL", "ALFD", "Strong-Q", "Costa", "Luo", "LM-DM", "LM-DR"):
        if f"{key}_b" not in sec:
            continue
        st = VSG_STYLES[key]
        ax_b.contour(sec["D_b"], sec["W_b"], sec[f"{key}_b"], [0.0], colors=[st["color"]], linewidths=[st["lw"]], linestyles=[st["ls"]], zorder=st["zorder"])
        ax_c.contour(sec["D_c"], sec["E_c"], sec[f"{key}_c"], [0.0], colors=[st["color"]], linewidths=[st["lw"]], linestyles=[st["ls"]], zorder=st["zorder"])

    ax_b.scatter([0.1], [0.0], s=22, color=ink, edgecolor="white", lw=0.7, zorder=9)
    ax_c.scatter([0.1], [1.0], s=22, color=ink, edgecolor="white", lw=0.7, zorder=9)

    ax_b.set(xlim=(-3.2, 2.9), ylim=(-4.0, 4.0))
    ax_b.set_xlabel(r"Power angle $\delta$ (rad)", fontweight="bold")
    ax_b.set_ylabel(r"Speed $\omega$", fontweight="bold")
    ax_b.set_xticks([-3, -1.5, 0, 1.5, 2.9])
    ax_b.set_xticklabels([r"$-3$", r"$-1.5$", r"$0$", r"$1.5$", r"$2.9$"])
    ax_b.set_yticks([-4, -2, 0, 2, 4])
    ax_b.set_title(r"(b) Section at $E = E^\star$", loc="left", pad=4.5)

    ax_c.set(xlim=(-3.2, 2.9), ylim=(0.05, 3.0))
    ax_c.set_xlabel(r"Power angle $\delta$ (rad)", fontweight="bold")
    ax_c.set_ylabel(r"$E$ (p.u.)", fontweight="bold")
    ax_c.set_xticks([-3, -1.5, 0, 1.5, 2.9])
    ax_c.set_xticklabels([r"$-3$", r"$-1.5$", r"$0$", r"$1.5$", r"$2.9$"])
    ax_c.set_yticks([0.5, 1.5, 2.5])
    ax_c.set_title(r"(c) Section at $\omega = 0$", loc="left", pad=4.5)

    # Panel (d): Log-scale horizontal bar chart (9 methods, grouped by baseline vs analytical)
    ax_d = fig.add_subplot(gs_bot[0])
    style_axes(ax_d, gx=True, gy=False, top=False, right=True)
    ax_d.tick_params(axis="y", left=False, right=False, pad=4.0)
    ax_d.set_xscale("log")
    xmin, xmax = 1.5e-2, 160.0

    y_positions, y_labels = [], []
    hist_count = sum(1 for r in rows if r["group"] in {"historical_frozen_rechecked", "fair_gpu_rerun_2026_12_19"})
    gap = 0.65

    for idx, r in enumerate(rows):
        y = float(idx) if idx < hist_count else float(idx) + gap
        y_positions.append(y)
        key = r["program_key"]
        st = VSG_STYLES[key]
        pct = float(r["pct_bigbox"])
        is_best = key == "LM-DR"
        disp = r["display_name"]
        y_labels.append(disp)
        ax_d.barh(
            y, pct - xmin, left=xmin, height=0.66,
            facecolor=st["bar_fill"], edgecolor=st["edge"],
            linewidth=0.90 if is_best else 0.65,
            hatch=st.get("hatch"), zorder=3,
        )
        ax_d.text(
            pct * 1.14, y, r["bar_label"],
            va="center", ha="left",
            fontsize=8.3 if is_best else 8.0,
            fontweight="bold",
            color=st["color"] if is_best else ink,
            zorder=5,
        )

    sep_y = hist_count - 0.5 + gap / 2.0
    ax_d.axhline(sep_y, color="#B0BAC5", linestyle="--", linewidth=0.75, zorder=2)
    ax_d.text(xmax * 0.86, 2.0, "Learning / Optimization", ha="right", va="center", fontsize=8.8, fontweight="bold", style="italic", color="#B86618")
    ax_d.text(xmax * 0.86, hist_count + gap + 1.2, "Analytical", ha="right", va="center", fontsize=8.8, fontweight="bold", style="italic", color="#5C6670")

    ax_d.set_yticks(y_positions)
    ax_d.set_yticklabels(y_labels, fontsize=8.3, fontweight="bold", color=ink)
    for tick_lbl, r in zip(ax_d.get_yticklabels(), rows):
        if r["program_key"] == "LM-DR":
            tick_lbl.set_color(VSG_STYLES["LM-DR"]["color"])

    ax_d.set_ylim(y_positions[-1] + 0.65, -0.65)
    ax_d.set_xlim(xmin, xmax)
    ax_d.set_xticks([3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0])
    ax_d.set_xticklabels([r"$0.03$", r"$0.1$", r"$0.3$", r"$1$", r"$3$", r"$10$", r"$30$", r"$100$"])
    ax_d.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
    ax_d.xaxis.set_minor_formatter(NullFormatter())
    ax_d.set_xlabel(r"Certified 3D volume (% of common box, log scale)", fontweight="bold")
    ax_d.set_title("(d) Certified 3D volume fractions", loc="left", pad=4.2)

    handles = [
        Line2D([], [], color=VSG_STYLES["LM-DR"]["color"], ls=VSG_STYLES["LM-DR"]["ls"], lw=2.1, label="LM-DR"),
        Line2D([], [], color=VSG_STYLES["LM-DM"]["color"], ls=VSG_STYLES["LM-DM"]["ls"], lw=1.5, label="LM-DM"),
        Line2D([], [], color=VSG_STYLES["Luo"]["color"], ls=VSG_STYLES["Luo"]["ls"], lw=1.6, label="Luo et al."),
        Line2D([], [], color=VSG_STYLES["Costa"]["color"], ls=VSG_STYLES["Costa"]["ls"], lw=1.5, label="Alberto et al."),
        Line2D([], [], color=VSG_STYLES["Strong-Q"]["color"], ls=VSG_STYLES["Strong-Q"]["ls"], lw=1.35, label="Strong-Q"),
        Line2D([], [], color=VSG_STYLES["ALFD"]["color"], ls=VSG_STYLES["ALFD"]["ls"], lw=1.45, label="ALFD (8-h best)"),
        Line2D([], [], color=VSG_STYLES["CoNSAL"]["color"], ls=VSG_STYLES["CoNSAL"]["ls"], lw=1.35, label="CoNSAL"),
        Patch(facecolor=VSG_STYLES["SOS-4"]["bar_fill"], edgecolor=VSG_STYLES["SOS-4"]["edge"], hatch="////", lw=0.7, label="SOS-4/6"),
    ]
    leg = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.992), ncol=4, frameon=False, fontsize=8.3, columnspacing=1.5)
    for txt in leg.get_texts():
        txt.set_fontweight("bold")
        txt.set_color(VSG_STYLES["LM-DR"]["color"] if txt.get_text() == "LM-DR" else ink)

    if out_dir is not None:
        save_figure(fig, "Fig4_VSG_CertifiedROA", out_dir)
    return fig
