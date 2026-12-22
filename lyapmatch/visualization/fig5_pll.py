"""Fig. 5 (PLL case P1) and the 58-case PLL parameter sweep."""

from __future__ import annotations

import csv
from fractions import Fraction
import json
from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp

from lyapmatch.models.pll import PLL_STUDY_BOX, build_pll_model, pll_preset
from lyapmatch.paths import certificates_dir, data_dir
from lyapmatch.visualization.style import PALETTE, apply_ieee_style, save_figure, style_axes


def roa_boundary(model: dict[str, Any], t_end: float = 120.0) -> list[np.ndarray]:
    """True ROA boundary: stable manifolds of the two saddles, integrated in reverse time."""
    rho, a, b, ds = model["rho_f"], model["alpha_f"], model["beta_f"], model["delta_star_f"]

    def back(_t: float, x: np.ndarray) -> list[float]:
        return [-x[1], (np.sin(x[0] + ds) - rho) + (a + b * np.cos(x[0] + ds)) * x[1]]

    def leave(_t: float, x: np.ndarray) -> float:
        return 6.0 - max(abs(x[0]), abs(x[1]))

    leave.terminal = True
    curves = []
    for qs in (model["q_uep_l"], model["q_uep_r"]):
        d, k = a + b * np.cos(qs + ds), np.cos(qs + ds)
        lam = (-d - np.sqrt(d * d - 4.0 * k)) / 2.0  # stable eigenvalue; eigenvector (1, lam)
        for sgn in (1.0, -1.0):
            sol = solve_ivp(back, (0.0, t_end), [qs + sgn * 1e-6, sgn * 1e-6 * lam], events=leave, rtol=1e-9, atol=1e-11, max_step=0.02)
            curves.append(sol.y)
    return curves


def plot_fig5_pll(
    *,
    case: str = "P1",
    out_dir: Path | None = None,
) -> plt.Figure:
    """Draw Fig. 5 for a representative PLL case (default: P1, ``rho=0.5, alpha=-0.4, beta=2``).

    Displays:
      - Panel (a): Certified ROA sets (V_0, LM-DM, Ding 257-union, SOS best, LM-DR) over
        LM-DR dissipation contours ``-L_f V_DR``, negative-damping hatching, and UEP
      - Panel (b): Zoom near the point where the damping changes sign
      - Panel (c): Certified area fractions from exact 8193-node velocity-interval quadrature.
    """
    apply_ieee_style(base_font_size=9.2)
    fname = "p1_representative.json" if case.upper() == "P1" else "benchmark_r04_a0_b1.json"
    cert_bundle = json.loads((certificates_dir() / "pll" / fname).read_text(encoding="utf-8"))
    pt = cert_bundle["point"]
    model = build_pll_model(Fraction(pt["rho"]), Fraction(pt["alpha"]), Fraction(pt["beta"]), case_id=pt["id"])
    q_sym, w_sym = model["states"]
    ql, qr = float(PLL_STUDY_BOX[0][0]), float(PLL_STUDY_BOX[0][1])
    wl, wr = float(PLL_STUDY_BOX[1][0]), float(PLL_STUDY_BOX[1][1])

    nx, ny = 360, 360
    qc = np.linspace(ql, qr, nx)
    wc = np.linspace(wl, wr, ny)
    QC, WC = np.meshgrid(qc, wc, indexing="ij")

    def _eval_expr(expr_str: str, q_box: list[str] | None = None) -> np.ndarray:
        ex = sp.sympify(expr_str, locals={"q": q_sym, "w": w_sym}, rational=True)
        fn = sp.lambdify((q_sym, w_sym), ex, "numpy")
        Z = np.broadcast_to(np.asarray(fn(QC, WC), dtype=float), QC.shape).copy()
        if q_box is not None:
            q0, q1 = float(Fraction(q_box[0])), float(Fraction(q_box[1]))
            Z[(QC < q0) | (QC > q1)] = np.inf
        return Z

    cands = cert_bundle["candidates"]
    dr_rec = cands["LM-DR"]
    ex_dr = sp.sympify(dr_rec["expression"], locals={"q": q_sym, "w": w_sym}, rational=True)
    neg_lfv_dr = sp.expand(-(sp.diff(ex_dr, q_sym) * model["spec"].field[0] + sp.diff(ex_dr, w_sym) * model["spec"].field[1]))
    fn_diss = sp.lambdify((q_sym, w_sym), neg_lfv_dr, "numpy")
    DISS = np.asarray(fn_diss(QC, WC), dtype=float)

    fig = plt.figure(figsize=(6.4, 8.8))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.35, 1.0, 0.95], hspace=0.42, left=0.18, right=0.96, top=0.91, bottom=0.07)
    ax, ax_z, ax_bar = (fig.add_subplot(gs[k]) for k in range(3))

    ink = PALETTE["ink"]
    nd_l, nd_r = model["neg_damp_l"], model["neg_damp_r"]
    roa = roa_boundary(model)

    # Panel (a): Phase portrait & LM-DR dissipation contours
    style_axes(ax, gx=False, gy=False)
    ax.set_xlim(ql, qr)
    ax.set_ylim(wl, wr)

    # Positive dissipation blue shading + subtle contour lines
    pos_levels = np.linspace(0.0, np.percentile(np.maximum(DISS, 0.0), 96), 14)
    ax.contourf(QC, WC, np.maximum(DISS, 0.0), levels=pos_levels, cmap="Blues", alpha=0.50, zorder=0)
    ax.contour(QC, WC, DISS, levels=pos_levels[1::2], colors=["#7FA7C7"], linewidths=0.55, linestyles="--", alpha=0.65, zorder=1)

    # Negative damping hatched bands
    if nd_l is not None and nd_l > ql:
        ax.add_patch(Rectangle((ql, wl), min(nd_l, qr) - ql, wr - wl, facecolor=PALETTE["neg_damp_fill"], edgecolor=PALETTE["neg_damp_edge"], hatch="///", alpha=0.52, lw=0, zorder=2))
        ax.axvline(nd_l, color="#7F8C8D", ls="--", lw=1.0, zorder=3)
    if nd_r is not None and nd_r < qr:
        ax.add_patch(Rectangle((max(nd_r, ql), wl), qr - max(nd_r, ql), wr - wl, facecolor=PALETTE["neg_damp_fill"], edgecolor=PALETTE["neg_damp_edge"], hatch="///", alpha=0.52, lw=0, zorder=2))
        ax.axvline(nd_r, color="#7F8C8D", ls="--", lw=1.0, zorder=3)
        ax.text(
            min(qr - 0.12, max(nd_r, ql) + 0.50 * (qr - max(nd_r, ql))),
            wr - 0.35,
            "Negative\ndamping",
            ha="center",
            va="top",
            fontsize=8.6,
            color="#6D4C41",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.82),
            zorder=7,
        )

    for y in roa:
        for axis in (ax, ax_z):
            axis.plot(y[0], y[1], color="#111827", lw=2.0, zorder=5.6)

    # V_0
    if cands["TEF"].get("certified"):
        Z_tef = _eval_expr(cands["TEF"]["expression"], cands["TEF"].get("cert_q_box"))
        for axis in (ax, ax_z):
            axis.contour(QC, WC, Z_tef, levels=[float(Fraction(cands["TEF"]["level_exact"]))], colors=["#6B7280"], linewidths=1.55, linestyles="--", zorder=4)

    # LM-DM
    if cands["LM-DM"].get("certified"):
        Z_dm = _eval_expr(cands["LM-DM"]["expression"], cands["LM-DM"].get("cert_q_box"))
        for axis in (ax, ax_z):
            axis.contour(QC, WC, Z_dm, levels=[float(Fraction(cands["LM-DM"]["level_exact"]))], colors=[PALETTE["lm_dm"]], linewidths=2.0, linestyles="-", zorder=5)

    # Ding 257-union envelope (stored in certificate bundle for instant plotting)
    ding_env = cert_bundle.get("ding_257_union_envelope")
    if ding_env:
        qd = np.asarray(ding_env["q"], dtype=float)
        dlo = np.asarray(ding_env["w_lo"], dtype=float)
        dhi = np.asarray(ding_env["w_hi"], dtype=float)
        ok_d = np.isfinite(dlo) & np.isfinite(dhi) & (dhi > dlo)
        if np.any(ok_d):
            for axis in (ax, ax_z):
                axis.plot(qd, np.where(ok_d, dlo, np.nan), color=PALETTE["ding_union"], ls="-.", lw=1.75, zorder=5.2)
            for axis in (ax, ax_z):
                axis.plot(qd, np.where(ok_d, dhi, np.nan), color=PALETTE["ding_union"], ls="-.", lw=1.75, zorder=5.2)
            idx_v = np.flatnonzero(ok_d)
            for ke in (idx_v[0], idx_v[-1]):
                ax.plot([qd[ke], qd[ke]], [dlo[ke], dhi[ke]], color=PALETTE["ding_union"], ls="-.", lw=1.5, zorder=5.2)

    # SOS best
    sos_best_key = None
    if cands.get("SOS-6", {}).get("certified") or cands.get("SOS-4", {}).get("certified"):
        s6 = cands.get("SOS-6", {}).get("box_percent", 0.0) if cands.get("SOS-6", {}).get("certified") else 0.0
        s4 = cands.get("SOS-4", {}).get("box_percent", 0.0) if cands.get("SOS-4", {}).get("certified") else 0.0
        sos_best_key = "SOS-6" if s6 >= s4 else "SOS-4"
        sb = cands[sos_best_key]
        Z_sos = _eval_expr(sb["expression"], sb.get("cert_q_box"))
        for axis in (ax, ax_z):
            axis.contour(QC, WC, Z_sos, levels=[float(Fraction(sb["level_exact"]))], colors=[PALETTE["sos_edge"]], linewidths=1.9, linestyles=":", zorder=5.4)

    # LM-DR (bold crimson)
    if dr_rec.get("certified"):
        Z_dr = _eval_expr(dr_rec["expression"], dr_rec.get("cert_q_box"))
        c_dr = float(Fraction(dr_rec["level_exact"]))
        ax.contourf(QC, WC, Z_dr, levels=[-1e9, c_dr], colors=[PALETTE["lm_dr"]], alpha=0.07, zorder=4.5)
        for axis in (ax, ax_z):
            axis.contour(QC, WC, Z_dr, levels=[c_dr], colors=[PALETTE["lm_dr"]], linewidths=2.35, linestyles="-", zorder=6.2)

    # SEP & UEP
    ax.scatter([0.0], [0.0], s=36, color="black", zorder=8)
    if ql <= model["q_uep_r"] <= qr:
        ax.scatter([model["q_uep_r"]], [0.0], marker="x", s=64, color=PALETTE["lm_dr_edge"], linewidths=2.0, zorder=8)
        ax.annotate("UEP", (model["q_uep_r"], 0.0), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.8, color=PALETTE["lm_dr_edge"], fontweight="bold", zorder=8)

    ax.set_xlabel(r"Angle deviation $q$ (rad)")
    ax.set_ylabel(r"Normalized speed $w$")
    ax.set_title("(a) Phase portrait & dissipation field", loc="left", pad=5)

    # Panel (b): zoom of the dashed box in (a)
    zq, zw = (0.48, 1.42), (-0.15, 0.94)
    ax.add_patch(Rectangle((zq[0], zw[0]), zq[1] - zq[0], zw[1] - zw[0], fill=False, edgecolor=ink, ls="--", lw=1.1, zorder=7))
    style_axes(ax_z, gx=False, gy=False)
    ax_z.set_xlim(*zq)
    ax_z.set_ylim(*zw)
    if nd_r is not None:
        ax_z.axvspan(nd_r, zq[1], facecolor=PALETTE["neg_damp_fill"], edgecolor=PALETTE["neg_damp_edge"], hatch="///", alpha=0.45, lw=0, zorder=1)
        ax_z.axvline(nd_r, color="#7F8C8D", ls="--", lw=1.0, zorder=3)
        ax_z.text(nd_r + 0.015, 0.84, r"$d(q)=0$", fontsize=8.6, color=PALETTE["slate"], zorder=7)
    ax_z.set_xlabel(r"Angle deviation $q$ (rad)")
    ax_z.set_ylabel(r"Normalized speed $w$")
    ax_z.set_title("(b) Zoom of the dashed box in (a)", loc="left", pad=5)

    # Panel (c): certified area bars
    style_axes(ax_bar, gx=True, gy=False, top=False, right=True)
    ax_bar.tick_params(axis="y", left=False, right=False)
    labels = [r"$V_0$", "LM-DM", "Ding (257)", "LM-DR", "SOS-6", "SOS-4"]
    vals = [
        cands["TEF"].get("box_percent", 0.0),
        cands["LM-DM"].get("box_percent", 0.0),
        cert_bundle["ding_257_union_box_percent"],
        dr_rec.get("box_percent", 0.0),
        cands["SOS-6"].get("box_percent", 0.0) if cands["SOS-6"].get("certified") else 0.0,
        cands["SOS-4"].get("box_percent", 0.0) if cands["SOS-4"].get("certified") else 0.0,
    ]
    y_pos = np.arange(len(labels))[::-1]
    fills = ["#DCE1E7", PALETTE["lm_dm"], "#DCE1E7", PALETTE["lm_dr"], "white", "white"]
    edges = ["#4A5568", PALETTE["lm_dm_edge"], PALETTE["ding_union"], PALETTE["lm_dr_edge"], PALETTE["sos_edge"], PALETTE["sos_edge"]]
    hatches = ["", "", "", "", "///", "///"]

    xmax = max(42.0, max(vals) * 1.28)
    ax_bar.set_xlim(0.0, xmax)
    ax_bar.set_ylim(-0.6, len(labels) - 0.4)
    ax_bar.axhline(1.5, color="#B0BAC5", ls="--", lw=0.85)
    for idx, (y, val, fc, ec, ht) in enumerate(zip(y_pos, vals, fills, edges, hatches)):
        ax_bar.barh(y, val, height=0.62, facecolor=fc, edgecolor=ec, linewidth=1.2, hatch=ht, zorder=3)
        is_dr = idx == 3
        ax_bar.text(val + xmax * 0.015, y, f"{val:.2f}%", va="center", ha="left", fontsize=8.8, fontweight="bold" if is_dr else "normal", color=PALETTE["lm_dr"] if is_dr else ink, zorder=4)

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels)
    ax_bar.set_xlabel(r"Certified area (% of box)")
    ax_bar.set_title("(c) Certified area", loc="left", pad=5)
    ax_bar.text(xmax * 0.97, 3.6, "Analytical", ha="right", va="center", fontsize=9.0, style="italic", color=PALETTE["slate"])
    ax_bar.text(xmax * 0.97, 0.5, "SOS-based", ha="right", va="center", fontsize=9.0, style="italic", color=PALETTE["sos_edge"])

    handles = [
        Line2D([], [], color="#111827", lw=2.0, label="True ROA"),
        Line2D([], [], color="#6B7280", ls="--", lw=1.7, label=r"$V_0$"),
        Line2D([], [], color=PALETTE["ding_union"], ls="-.", lw=1.8, label="Ding (257-union)"),
        Line2D([], [], color=PALETTE["lm_dr"], ls="-", lw=2.3, label="LM-DR"),
        Line2D([], [], color=PALETTE["lm_dm"], ls="-", lw=2.0, label="LM-DM"),
        Line2D([], [], color=PALETTE["sos_edge"], ls=":", lw=2.0, label=f"SOS-based ({sos_best_key or '4/6'})"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.992), ncol=3, frameon=False, columnspacing=1.2, handlelength=2.1)

    if out_dir is not None:
        save_figure(fig, f"Fig5_PLL_{case.upper()}", out_dir)
    return fig


def plot_pll_sweep_heatmaps(
    *,
    summary_csv: Path | None = None,
    out_dir: Path | None = None,
) -> plt.Figure:
    """Plot the 48-case coarse PLL sweep certified-area ratios (LM-DR vs Ding union & SOS best).

    Transparently displays both LM-DR-favorable regimes (>1, red) and baseline-favorable
    or failed regimes (<1, blue / 0%), as well as non-realizable ``alpha*beta >= 1`` cells (``*``).
    """
    apply_ieee_style(base_font_size=9.0)
    csv_path = summary_csv or (data_dir() / "pll" / "pll_sweep_summary.csv")
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["phase"] == "coarse"]

    rhos = sorted({float(r["rho"]) for r in rows})
    abs_list = sorted({float(r["alpha_over_beta"]) for r in rows})
    betas = sorted({float(r["beta"]) for r in rows})
    lookup = {(float(r["beta"]), float(r["alpha_over_beta"]), float(r["rho"])): r for r in rows}

    metrics = [
        ("CERT_LM_DR_vs_DingUnion_ratio", "LM-DR / Ding 257-Union"),
        ("CERT_LM_DR_vs_SOSBest_ratio", "LM-DR / SOS Best (4/6)"),
    ]

    fig, axes = plt.subplots(2, len(betas), figsize=(10.5, 6.3), constrained_layout=True)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#F4E6D4")
    norm = mcolors.TwoSlopeNorm(vmin=0.4, vcenter=1.0, vmax=2.2)

    for r_idx, (col_key, row_title) in enumerate(metrics):
        for c_idx, b_val in enumerate(betas):
            ax = axes[r_idx, c_idx]
            mat = np.full((len(abs_list), len(rhos)), np.nan)
            annots = [["" for _ in rhos] for _ in abs_list]
            for i, ab in enumerate(abs_list):
                for j, rh in enumerate(rhos):
                    rec = lookup[(b_val, ab, rh)]
                    s_val = rec[col_key]
                    dr_pct = float(rec["CERT_LM_DR_pct"])
                    tag = "" if rec["PHYS_realizable_pos_m"] == "True" else "*"
                    if s_val == "INF_BASE0":
                        mat[i, j] = np.nan
                        annots[i][j] = f"∞{tag}\n({dr_pct:.1f}/0)"
                    elif s_val == "BOTH_0":
                        mat[i, j] = np.nan
                        annots[i][j] = f"0/0{tag}"
                    else:
                        v = float(s_val)
                        mat[i, j] = v
                        annots[i][j] = f"{v:.2f}×{tag}\n({dr_pct:.1f}%)"

            im = ax.imshow(mat, origin="lower", aspect="auto", cmap=cmap, norm=norm)
            for i in range(len(abs_list)):
                for j in range(len(rhos)):
                    val = mat[i, j]
                    txt_color = "white" if (np.isfinite(val) and (val < 0.62 or val > 1.75)) else PALETTE["ink"]
                    weight = "bold" if (not np.isfinite(val) and "∞" in annots[i][j]) or (np.isfinite(val) and val >= 1.2) else "normal"
                    ax.text(j, i, annots[i][j], ha="center", va="center", fontsize=7.6, color=txt_color, fontweight=weight)
                    if abs(b_val - 1.0) < 1e-6 and abs(abs_list[i]) < 1e-6 and abs(rhos[j] - 0.4) < 1e-6:
                        ax.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="black", lw=1.6, ls="--"))

            ax.set_xticks(range(len(rhos)))
            ax.set_xticklabels([f"{x:.1f}" for x in rhos])
            ax.set_yticks(range(len(abs_list)))
            ax.set_yticklabels([f"{y:+.1f}" for y in abs_list])
            if r_idx == 0:
                ax.set_title(rf"$\beta = {b_val:g}$", fontweight="bold")
            if r_idx == 1:
                ax.set_xlabel(r"Loading ratio $\rho$")
            if c_idx == 0:
                ax.set_ylabel(f"{row_title}\n" + r"$\alpha / \beta$")
            neg_rows = [k for k, y in enumerate(abs_list) if y < 0]
            if neg_rows:
                ax.axhline(max(neg_rows) + 0.5, color="#8B2E2E", ls="--", lw=1.0, alpha=0.75)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, pad=0.02, extend="both")
    cbar.set_label("Certified Area Ratio (LM-DR / Baseline; >1 favors LM-DR)")
    fig.suptitle(
        "PLL 48-Case Coarse Sweep: Certified Area Ratios (Dashed box: (0.4, 0, 1) benchmark; red line: $\\alpha<0$; `*`: $1-\\alpha\\beta\\leq 0$)",
        fontsize=10.0,
        fontweight="bold",
    )

    if out_dir is not None:
        save_figure(fig, "Supp_PLL_Sweep_Heatmaps", out_dir)
    return fig
