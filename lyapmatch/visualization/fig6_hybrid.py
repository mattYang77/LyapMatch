"""Fig. 6: 5-state mixed GFL-GFM (H2) on the wide box, with SOS baselines."""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import sympy as sp

from lyapmatch.models.hybrid import HybridParams, build_hybrid_model, hybrid_presets
from lyapmatch.paths import certificates_dir, data_dir
from lyapmatch.visualization._curl import hybrid_curl_defects
from lyapmatch.visualization.style import IEEE_DOUBLE_COL_IN, PALETTE, apply_ieee_style, save_figure, style_axes


def axis_reach(fn, level: float, eq: list[float], half: np.ndarray, sign: float, n: int = 20001) -> np.ndarray:
    """Signed distance from ``x*`` to the first crossing of ``V = level`` along each axis, per box half-width."""
    t = np.linspace(0.0, 1.0, n)
    out = np.empty(len(eq))
    for i in range(len(eq)):
        x = [np.full(n, e) for e in eq]
        x[i] = eq[i] + sign * half[i] * t
        above = np.flatnonzero(np.asarray(fn(*x), dtype=float) > level)
        out[i] = sign * (t[above[0]] if above.size else 1.0)
    return out


def plot_fig6_hybrid(
    *,
    h2_cert_path: Path | None = None,
    h2_summary_path: Path | None = None,
    h2_sos_summary_path: Path | None = None,
    out_dir: Path | None = None,
) -> plt.Figure:
    """Reproduce the 4-panel IEEE double-column figure for the 5-state H2 system (wide box).

    Panels:
      (a) Lossless vs. lossy path-dependence curl defects ``|K_{ab}(z*)|`` at ``H = I``
      (b) Nominal ``chi = (V_cert / V_box)^{1/5}`` (%) ablation ladder + matched SOS baselines
      (c) Nominal 2D angle section at ``E = E*, w = 0`` (final function, row correction only, without it)
      (d) Nominal interval-verified axial reaches relative to wide-box half-widths.
    """
    apply_ieee_style(base_font_size=8.8)
    c_path = h2_cert_path or (certificates_dir() / "hybrid" / "h2_cases.json")
    s_path = h2_summary_path or (data_dir() / "hybrid" / "h2_summary.json")
    sos_path = h2_sos_summary_path or (data_dir() / "hybrid" / "h2_sos_summary.json")
    certs = json.loads(c_path.read_text(encoding="utf-8"))
    summary = json.loads(s_path.read_text(encoding="utf-8"))
    sos_sum = json.loads(sos_path.read_text(encoding="utf-8"))

    ink = PALETTE["ink"]
    red = PALETTE["lm_dr"]
    red_dark = PALETTE["lm_dr_edge"]
    blue = PALETTE["lm_dm"]
    amber = "#D9822B"

    fig = plt.figure(figsize=(IEEE_DOUBLE_COL_IN * 1.24, 5.95))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.28, left=0.075, right=0.985, top=0.89, bottom=0.10)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # ---- Panel (a): Lossless vs lossy path-dependence defects ----
    style_axes(ax_a, gx=False, gy=True)
    presets = hybrid_presets(5)
    nom_p = presets["H2_N"]
    lossless_p = HybridParams(**{**nom_p.__dict__, "case_id": "H2_lossless", "R_g": sp.Integer(0), "R_M": sp.Integer(0)})

    defect_specs = [
        ("Lossless\n($g_{\\mathrm{tr}}=0$)", build_hybrid_model(lossless_p)),
        ("Nominal", build_hybrid_model("H2_N")),
        ("High\n$R/X$", build_hybrid_model("H2_L")),
        ("Weak\nGrid", build_hybrid_model("H2_W")),
        ("High\n$k_p/k_i$", build_hybrid_model("H2_P")),
        ("Low\n$D_M$", build_hybrid_model("H2_D")),
    ]
    k_dl_dm, k_dl_e_clean, k_dl_e_chain, k_dm_e = [], [], [], []
    for _, mdl in defect_specs:
        Kc, Kf = hybrid_curl_defects(mdl)
        k_dl_dm.append(abs(Kc[0, 1]))
        c_val = abs(Kc[0, 2])
        f_val = abs(Kf[0, 2])
        k_dl_e_clean.append(c_val)
        k_dl_e_chain.append(max(0.0, f_val - c_val))
        k_dm_e.append(abs(Kc[1, 2]))

    x_a = np.arange(len(defect_specs))
    bw = 0.25
    ax_a.bar(x_a - bw, k_dl_dm, width=bw, color="#1F77B4", edgecolor="#16527A", lw=0.6, label=r"$|K_{\delta_L\delta_M}|$ (ctrl. struct.)", zorder=3)
    ax_a.bar(x_a, k_dl_e_clean, width=bw, color="#5C6BC0", edgecolor="#3D4A96", lw=0.6, label=r"$|K_{\delta_L E}^{\mathrm{clean}}|$", zorder=3)
    ax_a.bar(x_a, k_dl_e_chain, bottom=k_dl_e_clean, width=bw, facecolor="#D6DBF5", edgecolor="#5C6BC0", hatch="///", lw=0.6, label=r"5D chain-rule $\Delta|K_{\delta_L E}|$", zorder=3)
    ax_a.bar(x_a + bw, k_dm_e, width=bw, color="#D97724", edgecolor="#9C5112", lw=0.6, label=r"$|K_{\delta_M E}|=2(h_M/J)g_{\mathrm{tr}}E$", zorder=3)
    ax_a.axvline(0.5, color="#94A3B8", ls="--", lw=0.9, zorder=2)
    ax_a.text(0 + bw + 0.04, 0.10, "0.00", ha="center", va="bottom", fontsize=7.2, color="#9C5112", fontweight="bold")

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([lbl for lbl, _ in defect_specs], fontsize=7.8)
    ax_a.set_ylim(0, 6.2)
    ax_a.set_ylabel(r"$|K_{ab}(z^\star)|$ at $H = I$")
    ax_a.set_title("(a) Lossless vs. lossy path-dependence defects", loc="left", pad=5)
    ax_a.legend(loc="upper left", ncol=2, fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", handlelength=1.2, columnspacing=0.8)

    # ---- Panel (b): Nominal H2_N ablation ladder + SOS baselines ----
    style_axes(ax_b, gx=False, gy=True)
    h2n = summary["cases"]["H2_N"]
    sos_lookup = {r["name"]: r for r in sos_sum["cvxpy_clarabel_exact_quotient"]}
    sos_m06 = sos_lookup["SOS-4q-b1_m06lin"]
    sos_4a = sos_lookup["SOS-4q-b1_bilin_diag"]
    sos_6a = sos_lookup["SOS-6q-b1_bilin_diag"]

    grey = "#8A929C"
    steps_b = [
        ("Without\nrow corr.", h2n["A2_frozen_diag"]["chi_cert_pct"], blue),
        ("Row\ncorrection", h2n["A3_damp_only"]["chi_cert_pct"], grey),
        ("+ voltage\nweight $a_E$", h2n["M0_matched_E"]["chi_cert_pct"], grey),
        ("+ quadratic\nshaping", h2n["with_row_correction"]["chi_cert_pct"], red),
    ]
    sos_b = [("SOS-4", sos_m06), ("SOS-4\n($V$–$s$)", sos_4a), ("SOS-6\n($V$–$s$)", sos_6a)]
    ax_b.plot(range(4), [v for _, v, _ in steps_b], color="#C9D1D9", lw=3.0, zorder=2)
    for i, (_, chi, col) in enumerate(steps_b):
        ax_b.scatter([i], [chi], s=48, color=col, edgecolor=ink, lw=0.6, zorder=5)
        ax_b.text(i + 0.12, chi, f"{chi:.1f}%", va="center", fontsize=7.6, fontweight="bold" if i == 3 else "normal", color=ink)
    chi_lim = h2n["with_row_correction"]["chi_phys_pct"]
    ax_b.scatter([3], [chi_lim], marker="D", s=32, facecolor="white", edgecolor=red_dark, lw=1.25, zorder=6)
    ax_b.text(3.12, chi_lim, f"{chi_lim:.1f}%", va="center", fontsize=7.6, color=red_dark)
    for i, (_, rec) in enumerate(sos_b, start=4):
        ax_b.scatter([i], [rec["chi_pct"]], s=48, color=amber, edgecolor="#9C5112", lw=0.6, zorder=5)
        ax_b.text(i, rec["chi_pct"] + 2.0, f"{rec['chi_pct']:.1f}%", ha="center", va="bottom", fontsize=7.6, color=ink)
        if i > 4:
            ax_b.scatter([i], [rec["chi_phys_pct"]], marker="D", s=32, facecolor="white", edgecolor="#9C5112", lw=1.25, zorder=6)
            ax_b.text(i, rec["chi_phys_pct"] - 2.0, f"{rec['chi_phys_pct']:.1f}%", ha="center", va="top", fontsize=7.6, color="#9C5112")
    ax_b.axvline(3.62, color="#94A3B8", ls="--", lw=0.9, zorder=2)
    ax_b.set_xticks(range(7))
    ax_b.set_xticklabels([r[0] for r in steps_b] + [r[0] for r in sos_b], fontsize=7.4)
    ax_b.set_xlim(-0.4, 6.5)
    ax_b.set_ylim(0, 52)
    ax_b.set_ylabel(r"$\chi = (V_{\mathrm{cert}}/V_{\mathrm{box}})^{1/5}$ (%)")
    ax_b.set_title(r"(b) Nominal: per-axis equivalent $\chi$", loc="left", pad=5)
    ax_b.text(0.02, 0.96, "Strong-Q: N/C | Bare/Indep.: Refuted", transform=ax_b.transAxes, ha="left", va="top", fontsize=7.0, color=PALETTE["slate"],
              bbox=dict(boxstyle="round,pad=0.16", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.55))

    # ---- Panel (c): Nominal 2D angle section at E = E*, w = 0 ----
    style_axes(ax_c, gx=True, gy=True)
    m_nom = build_hybrid_model("H2_N")
    states = m_nom["states"]
    sym_loc = {str(s): s for s in states}
    eq_nom = [float(x) for x in m_nom["spec"].eq]

    u = np.linspace(-1.6, 1.6, 261)
    v = np.linspace(-1.0, 1.0, 261)
    DX, DY = np.meshgrid(u, v)

    c_nom = certs["cases"]["H2_N"]
    ex_m2 = sp.sympify(c_nom["with_row_correction"]["expression"], locals=sym_loc, rational=True)
    fn_m2 = sp.lambdify(states, ex_m2, "numpy")
    Zm2 = np.asarray(fn_m2(eq_nom[0] + DX, eq_nom[1] + DY, eq_nom[2], 0.0, 0.0), dtype=float)
    cm2_cert = float(Fraction(c_nom["with_row_correction"]["c_cert_exact"]))
    cm2_phys = float(Fraction(c_nom["with_row_correction"]["c_phys_exact"]))

    ax_c.contourf(DX, DY, Zm2, levels=[-1e9, cm2_cert], colors=[red], alpha=0.12, zorder=2)
    ax_c.contour(DX, DY, Zm2, levels=[cm2_cert], colors=[red], linewidths=2.0, linestyles="-", zorder=4)
    ax_c.contour(DX, DY, Zm2, levels=[cm2_phys], colors=[red_dark], linewidths=1.45, linestyles="--", zorder=5)

    # Row correction only, and without it
    for key_lbl, col_l, ls_l, lw_l, z_l in (
        ("A3_damp_only", grey, "-", 1.5, 5.4),
        ("A2_frozen_diag", blue, "-", 1.35, 5.8),
    ):
        rec_l = c_nom["ladder"][key_lbl]
        ex_l = sp.sympify(rec_l["expression"], locals=sym_loc, rational=True)
        fn_l = sp.lambdify(states, ex_l, "numpy")
        Zl = np.asarray(fn_l(eq_nom[0] + DX, eq_nom[1] + DY, eq_nom[2], 0.0, 0.0), dtype=float)
        ax_c.contour(DX, DY, Zl, levels=[float(Fraction(rec_l["c_cert_exact"]))], colors=[col_l], linewidths=lw_l, linestyles=ls_l, zorder=z_l)

    ax_c.axvline(-1.25, color="#94A3B8", ls="-.", lw=0.8, zorder=1)
    ax_c.axvline(1.25, color="#94A3B8", ls="-.", lw=0.8, zorder=1)
    ax_c.scatter([0.0], [0.0], s=24, color=ink, edgecolor="white", lw=0.6, zorder=8)
    ax_c.set_xlim(-1.6, 1.6)
    ax_c.set_ylim(-0.95, 0.95)
    ax_c.set_xlabel(r"GFL angle $\Delta\delta_L$ (rad)")
    ax_c.set_ylabel(r"GFM angle $\Delta\delta_M$ (rad)")
    ax_c.set_title(r"(c) Nominal: section at $E = E^\star,\; w = 0$", loc="left", pad=5)

    # ---- Panel (d): Nominal axial reach relative to wide-box half-width ----
    style_axes(ax_d, gx=False, gy=True)
    ax_labels = [
        r"$\Delta\delta_L$" + "\n" + r"$\pm 115^\circ$",
        r"$\Delta\delta_M$" + "\n" + r"$\pm 115^\circ$",
        r"$\Delta E$" + "\n" + r"$\pm 0.3$ p.u.",
        r"$\Delta f_L$" + "\n" + r"$\pm 8.5$ Hz",
        r"$\Delta f_M$" + "\n" + r"$\pm 5.6$ Hz",
    ]
    x_d = np.arange(5)
    ext_w = h2n["with_row_correction"]["axial_reach_frac"]
    ext_phys = h2n["with_row_correction"]["axial_reach_phys_frac"]

    ax_d.axhline(0.0, color=PALETTE["spine"], lw=0.8, zorder=1)
    # Reach of the two earlier functions: first crossing of V = c along each axis
    half = np.array([2.0, 2.0, 0.3, 6.0, 4.0])
    for key_l, col_l, ls_l in (("A3_damp_only", grey, "-"), ("A2_frozen_diag", blue, "-")):
        rec_l = c_nom["ladder"][key_l]
        fn_l = sp.lambdify(states, sp.sympify(rec_l["expression"], locals=sym_loc, rational=True), "numpy")
        for sgn in (1.0, -1.0):
            ax_d.plot(x_d, axis_reach(fn_l, float(Fraction(rec_l["c_cert_exact"])), eq_nom, half, sgn), ls_l, color=col_l, lw=1.3, zorder=4)
    ax_d.fill_between(x_d, ext_w["neg"], ext_w["pos"], color=red, alpha=0.12, zorder=2)
    ax_d.plot(x_d, ext_w["pos"], "-o", color=red, lw=2.0, ms=4.5, zorder=5)
    ax_d.plot(x_d, ext_w["neg"], "-o", color=red, lw=2.0, ms=4.5, zorder=5)

    ax_d.plot(x_d, ext_phys["pos"], "--D", color=red_dark, markerfacecolor="white", lw=1.4, ms=4.6, zorder=6)
    ax_d.plot(x_d, ext_phys["neg"], "--D", color=red_dark, markerfacecolor="white", lw=1.4, ms=4.6, zorder=6)

    ann_pos = [r"$\pm 70^\circ$", r"$\pm 31^\circ$", "+0.267 p.u.", r"$\pm 5.5$ Hz", r"$\pm 2.7$ Hz"]
    for i, txt in enumerate(ann_pos):
        ax_d.text(i, ext_w["pos"][i] + 0.06, txt, ha="center", va="bottom", fontsize=7.4, color=red_dark, fontweight="bold")
    ax_d.text(2, ext_w["neg"][2] - 0.06, "-0.261 p.u.", ha="center", va="top", fontsize=7.4, color=red_dark, fontweight="bold")

    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(ax_labels, fontsize=7.8)
    ax_d.set_xlim(-0.4, 4.4)
    ax_d.set_ylim(-1.12, 1.12)
    ax_d.set_ylabel("Reach / wide-box half-width")
    ax_d.set_title("(d) Nominal: reach along each state axis", loc="left", pad=5)

    handles = [
        Line2D([], [], color=red, marker="o", lw=2.0, ms=5.2, label="Row corr. + $a_E$ + shaping"),
        Line2D([], [], color=red_dark, marker="D", markerfacecolor="white", ls="--", lw=1.5, ms=5.2, label="Same, within limits"),
        Line2D([], [], color=grey, lw=1.6, label="Row correction only"),
        Line2D([], [], color=blue, lw=1.6, label="Without row correction"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.992), ncol=4, frameon=False, fontsize=7.8, columnspacing=1.2)

    if out_dir is not None:
        save_figure(fig, "Fig6_Hybrid5D_GFLGFM", out_dir)
    return fig
