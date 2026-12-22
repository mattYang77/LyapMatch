"""Fig. 3: nominal lossy VSG, integration paths, residuals and Lie derivatives (D = 5)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np
import sympy as sp

_RC = {
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.labelsize": 8.4,
    "axes.titlesize": 8.4,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.6,
    "axes.linewidth": 0.72,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": True,
}


def plot_fig3_mechanism(*, out_dir: Path | None = None) -> plt.Figure:
    """Draw Fig. 3 exactly as printed in the paper. Everything is computed from the model equations."""
    with plt.rc_context(_RC):
        return _draw(out_dir)


def _draw(out_dir: Path | None) -> plt.Figure:
    # Palette
    INK = "#1C242B"
    SPINE = "#2B2B2B"
    SLATE = "#475569"
    SLATE_LIGHT = "#7C96AB"
    GRID = "#E2E8F0"
    LM_DM = "#2878B5"
    LM_DR = "#C82423"
    ROSE_DEEP = "#8F2625"
    ROSE_BORDER = "#C98A7B"

    # Symbolic VSG model, D = 5
    delta, E, w = sp.symbols("delta E w", real=True)
    J, D, T_E, k_Q = sp.Rational(1), sp.Rational(5), sp.Rational(1, 5), sp.Rational(2)
    b_l, g_l, V_g = sp.Rational(4, 5), sp.Rational(1, 10), sp.Rational(1)
    d0, E0, E_ref = sp.Rational(1, 10), sp.Rational(1), sp.Rational(1)

    P_e = sp.expand(g_l * E**2 + E * V_g * (b_l * sp.sin(delta) - g_l * sp.cos(delta)))
    Q_e = sp.expand(b_l * E**2 - E * V_g * (b_l * sp.cos(delta) + g_l * sp.sin(delta)))
    P_m = P_e.subs({delta: d0, E: E0})
    Q_ref = Q_e.subs({delta: d0, E: E0})
    F_E = sp.expand(-k_Q * (Q_e - Q_ref + (E - E_ref) / k_Q) / T_E)
    G = sp.expand((P_m - P_e) / J)
    field = (w, F_E, sp.expand(G - D * w))

    a = b_l * sp.cos(delta) + g_l * sp.sin(delta)
    a0 = a.subs(delta, d0)
    U_ac = sp.expand(
        (g_l * E0**2 - P_m) * (delta - d0)
        - V_g * (E * a - E0 * a0)
        + sp.Rational(1, 2) * b_l * (E**2 - E0**2)
        + (E - E0) / k_Q
        - (Q_ref + E_ref / k_Q) * sp.log(E / E0)
    )
    q = delta - d0

    # Exact illustrative coefficients from manuscript Fig. 3
    V0 = U_ac + sp.Rational(1, 2) * J * w**2
    eta_dm = sp.Rational(14, 97)
    V_dm = U_ac + eta_dm * q * w + sp.Rational(1, 2) * J * w**2
    aU_dr = sp.Rational(269, 117)
    beta_dr = sp.Rational(57, 148)
    V_dr = aU_dr * U_ac + (beta_dr * eta_dm * q) * w + sp.Rational(1, 2) * J * w**2

    def lie_fn(V_expr):
        lf = sp.expand(sp.diff(V_expr, delta) * field[0] + sp.diff(V_expr, E) * field[1] + sp.diff(V_expr, w) * field[2])
        return sp.lambdify((delta, E, w), lf, "numpy")

    lf_v0 = lie_fn(V0)
    lf_dm = lie_fn(V_dm)
    lf_dr = lie_fn(V_dr)
    FE_fn = sp.lambdify((delta, E), F_E, "numpy")

    d_hat_f, E_hat_f, w_hat_f = 13.0 / 10.0, 169.0 / 250.0, 1.0 / 200.0
    d0_f, E0_f = float(d0), float(E0)

    r_delta_hat = float(g_l) * (E_hat_f**2 - E0_f**2)
    bound_hat = (r_delta_hat**2) / (4.0 * float(D))
    lf_v0_hat = float(lf_v0(d_hat_f, E_hat_f, w_hat_f))
    lf_dm_hat = float(lf_dm(d_hat_f, E_hat_f, w_hat_f))
    lf_dr_hat = float(lf_dr(d_hat_f, E_hat_f, w_hat_f))
    FE_hat = float(FE_fn(d_hat_f, E_hat_f))

    Gamma_E_hat = float(T_E) / (float(k_Q) * E_hat_f)
    disc_w = r_delta_hat**2 - 4.0 * float(D) * Gamma_E_hat * (FE_hat**2)
    w_root_lo = (-r_delta_hat - np.sqrt(max(disc_w, 0.0))) / (2.0 * float(D))
    w_root_hi = (-r_delta_hat + np.sqrt(max(disc_w, 0.0))) / (2.0 * float(D))

    # Figure layout
    def style_ax(ax):
        ax.set_facecolor("#FAFCFE")
        ax.grid(True, linestyle="--", linewidth=0.45, color=GRID, alpha=0.95, zorder=0)
        for s in ax.spines.values():
            s.set_color(SPINE)
            s.set_linewidth(0.72)

    fig = plt.figure(figsize=(3.4882, 2.8346))
    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[1.15, 0.92],
        width_ratios=[0.96, 1.04],
        hspace=0.49, wspace=0.42,
        left=0.145, right=0.975, top=0.858, bottom=0.125,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # ---- Panel (a): integration paths, the potential gap and the residual each path leaves ----
    style_ax(ax_a)
    C_ANG = "#334155"   # angle-first path (dashed, dark slate)
    C_VOL = "#7A4FA3"   # voltage-first path (solid, muted violet)
    g_f = float(g_l)
    YLO, YHI = 0.40, 1.13
    XLO, XHI = -0.08, 1.60
    ax_a.set_xlim(XLO, XHI)
    ax_a.set_ylim(YLO, YHI)

    # screen-equal scale: same inches per unit residual on both axes
    fig.canvas.draw()
    bb = ax_a.get_position()
    ax_w_in, ax_h_in = bb.width * fig.get_figwidth(), bb.height * fig.get_figheight()
    IN_PER_R = 0.30 / 0.1623            # |r| = 0.162 -> 0.30 in
    sx = IN_PER_R * ((XHI - XLO) / ax_w_in)    # data rad per unit residual
    sy = IN_PER_R * ((YHI - YLO) / ax_h_in)

    r_d_hat = g_f * (E_hat_f**2 - E0_f**2)                 # -0.054 (angle first)
    r_E_hat = -2.0 * g_f * E_hat_f * (d_hat_f - d0_f)      # -0.162 (voltage first)
    U_ang_hat = float(U_ac.subs({delta: d_hat_f, E: E_hat_f}))
    U_vol_hat = U_ang_hat + g_f * (d_hat_f - d0_f) * (E_hat_f**2 - E0_f**2)
    dU_hat = U_ang_hat - U_vol_hat                          # 0.065 = area integral of 2 g E

    # potential gap: rectangle = integral of the defect 2 g_l E
    ax_a.add_patch(Rectangle((d0_f, E_hat_f), d_hat_f - d0_f, E0_f - E_hat_f,
                             facecolor="#DCE7F3", edgecolor="none", alpha=0.52, zorder=1))
    dd = np.linspace(XLO, XHI, 220); ee = np.linspace(YLO, 1.12, 260)
    DD, EE = np.meshgrid(dd, ee)
    ax_a.contour(DD, EE, FE_fn(DD, EE), levels=[0.0], colors=[INK], linestyles="-.", linewidths=0.80, zorder=2)

    # residual ribbons along the last segment of each path (Prop. 1: the residual builds up there);
    # ribbon width = |residual| at that point, drawn in the residual's own direction
    Es = np.linspace(E0_f, E_hat_f, 80)
    wd = sx * np.abs(g_f * (Es**2 - E0_f**2))
    ax_a.fill_betweenx(Es, d_hat_f - wd, d_hat_f, color=C_ANG, alpha=0.38, lw=0, zorder=3)
    ax_a.plot(d_hat_f - wd, Es, color=C_ANG, lw=0.6, zorder=3)
    ds = np.linspace(d0_f, d_hat_f, 80)
    th = sy * np.abs(2.0 * g_f * E_hat_f * (ds - d0_f))
    ax_a.fill_between(ds, E_hat_f - th, E_hat_f, color=C_VOL, alpha=0.34, lw=0, zorder=3)
    ax_a.plot(ds, E_hat_f - th, color=C_VOL, lw=0.6, zorder=3)
    ax_a.text(d_hat_f + 0.15, 0.86, r"$r_\delta\!=\!{-}0.054$", fontsize=6.6, color=C_ANG,
              ha="center", va="center", rotation=90, zorder=7)
    ax_a.text(0.86, 0.418, r"$r_E\!=\!{-}0.162$", fontsize=6.6, color=C_VOL, ha="center", va="bottom", zorder=7)

    # paths
    ax_a.plot([d0_f, d_hat_f, d_hat_f], [E0_f, E0_f, E_hat_f], color=C_ANG, ls="--", lw=1.30, zorder=4)
    ax_a.plot([d0_f, d0_f, d_hat_f], [E0_f, E_hat_f, E_hat_f], color=C_VOL, ls="-", lw=1.30, zorder=4)
    for (x0, y0, x1, y1, c) in [(0.64, E0_f, 0.76, E0_f, C_ANG), (d_hat_f, 0.87, d_hat_f, 0.81, C_ANG),
                                (d0_f, 0.86, d0_f, 0.80, C_VOL), (0.40, E_hat_f, 0.52, E_hat_f, C_VOL)]:
        ax_a.annotate("", xy=(x1, y1), xytext=(x0, y0),
                      arrowprops=dict(arrowstyle="-|>", color=c, lw=1.0, mutation_scale=7), zorder=5)
    ax_a.text(0.70, 1.022, r"$\delta$ first", fontsize=6.6, color=C_ANG, ha="center", va="bottom")
    ax_a.text(0.015, 0.84, r"$E$ first", fontsize=6.6, color=C_VOL, ha="center", va="center", rotation=90)
    ax_a.text(0.50, 0.775, r"$\Delta U\!=\!%.3f$" % dU_hat, fontsize=6.8, color="#3E5C76", ha="center", va="center", zorder=7)

    # markers
    ax_a.scatter([d0_f], [E0_f], s=16, color=INK, zorder=8)
    ax_a.scatter([d_hat_f], [E0_f], s=16, facecolor="white", edgecolor=C_ANG, lw=0.9, zorder=8)
    ax_a.scatter([d0_f], [E_hat_f], s=16, facecolor="white", edgecolor=C_VOL, lw=0.9, zorder=8)
    ax_a.scatter([d_hat_f], [E_hat_f], marker="X", s=32, color=INK, edgecolor="white", lw=0.5, zorder=9)
    ax_a.text(d_hat_f + 0.10, E_hat_f - 0.085, r"$\hat{x}$", fontsize=7.6, color=INK, ha="center", va="top")

    ax_a.set_xticks([0.0, 0.6, 1.2])
    ax_a.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax_a.set_xlabel(r"$\delta$ (rad)", labelpad=2)
    ax_a.set_ylabel(r"$E$ (p.u.)", labelpad=2)
    ax_a.set_title("(a)", loc="left", pad=4, fontweight="bold", color=INK)

    # ---- Panel (b): Lie derivatives along w ----
    style_ax(ax_b)
    w_grid = np.linspace(-0.105, 0.105, 401)
    y_v0 = 1e2 * lf_v0(d_hat_f, E_hat_f, w_grid)
    y_dm = 1e2 * lf_dm(d_hat_f, E_hat_f, w_grid)
    y_dr = 1e2 * lf_dr(d_hat_f, E_hat_f, w_grid)

    ax_b.axhline(0.0, color=SPINE, lw=0.60, zorder=1)
    ax_b.plot(w_grid, y_v0, color=SLATE, ls="--", lw=1.25, zorder=3)
    ax_b.plot(w_grid, y_dm, color=LM_DM, ls="-", lw=1.50, zorder=4)
    ax_b.plot(w_grid, y_dr, color=LM_DR, ls="-", lw=1.50, zorder=5)

    # Crisp dashed zoom box (RGBA facecolor so dashed edgecolor stays razor-sharp!)
    ax_b.add_patch(
        Rectangle(
            (-0.005, -1.7), 0.021, 3.4,
            facecolor=(0.784, 0.141, 0.137, 0.10),
            edgecolor=ROSE_DEEP, ls="--", lw=0.85, zorder=6,
        )
    )
    ax_b.text(0.023, 0.9, "(c)", fontsize=7.2, color=ROSE_DEEP, fontweight="bold", va="bottom")

    ax_b.scatter([w_hat_f], [1e2 * lf_v0_hat], marker="X", s=32, color=INK, edgecolor="white", lw=0.45, zorder=7)
    ax_b.scatter([w_hat_f], [1e2 * lf_dm_hat], s=18, facecolor="white", edgecolor=LM_DM, lw=1.15, zorder=7)
    ax_b.scatter([w_hat_f], [1e2 * lf_dr_hat], s=18, facecolor="white", edgecolor=LM_DR, lw=1.15, zorder=7)

    ax_b.annotate(
        r"$-8.5{\times}10^{-2}$",
        xy=(w_hat_f - 0.003, 1e2 * lf_dm_hat - 0.3),
        xytext=(-0.097, -19.8),
        fontsize=6.9, color=LM_DM, zorder=8,
        arrowprops=dict(arrowstyle="-", color=LM_DM, lw=0.75, shrinkA=0, shrinkB=2),
        bbox=dict(boxstyle="round,pad=0.13", facecolor="#F4F8FC", edgecolor="none", alpha=0.92),
    )
    ax_b.annotate(
        r"$-2.94{\times}10^{-2}$",
        xy=(w_hat_f + 0.003, 1e2 * lf_dr_hat - 0.25),
        xytext=(0.017, -10.5),
        fontsize=6.9, color=LM_DR, zorder=8,
        arrowprops=dict(arrowstyle="-", color=LM_DR, lw=0.75, shrinkA=0, shrinkB=2),
        bbox=dict(boxstyle="round,pad=0.13", facecolor="#FDF4F4", edgecolor="none", alpha=0.94),
    )

    ax_b.set_xlim(-0.105, 0.105)
    ax_b.set_ylim(-23.2, 4.3)
    ax_b.set_xticks([-0.1, 0.0, 0.1])
    ax_b.set_yticks([-20, -10, 0])
    ax_b.set_xlabel(r"$w$", labelpad=2)
    ax_b.set_ylabel(r"$10^2\,\mathcal{L}_f V$", labelpad=2)
    ax_b.set_title("(b)", loc="left", pad=4, fontweight="bold", color=INK)

    # ---- Panel (c): Harmonized Zoom near x_hat ----
    style_ax(ax_c)
    w_zoom = np.linspace(-3.5e-3, 14.5e-3, 500)
    x_zoom = 1e3 * w_zoom
    y_zoom = 1e4 * lf_v0(d_hat_f, E_hat_f, w_zoom)

    ax_c.axhline(0.0, color=SPINE, lw=0.65, zorder=2)
    ax_c.axhline(1e4 * bound_hat, color=ROSE_DEEP, ls=":", lw=1.05, zorder=2)

    # Soft vertical gradient fill under the positive arch (muted rose-crimson, alpha 0.04 -> 0.25)
    mask_pos = y_zoom > 0.0
    x_pos = np.concatenate([[1e3 * w_root_lo], x_zoom[mask_pos], [1e3 * w_root_hi]])
    y_pos = np.concatenate([[0.0], y_zoom[mask_pos], [0.0]])
    poly_verts = np.column_stack([x_pos, y_pos])
    clip_patch = PathPatch(MplPath(poly_verts), facecolor="none", edgecolor="none", transform=ax_c.transData)
    ax_c.add_patch(clip_patch)

    grad = np.linspace(0.0, 1.0, 128).reshape(-1, 1)
    rose_cmap = LinearSegmentedColormap.from_list(
        "muted_rose_fade",
        [(0.784, 0.141, 0.137, 0.04), (0.784, 0.141, 0.137, 0.25)],
    )
    im = ax_c.imshow(
        grad, origin="lower", aspect="auto", cmap=rose_cmap,
        extent=[1e3 * w_root_lo, 1e3 * w_root_hi, 0.0, 1e4 * bound_hat * 1.05],
        zorder=3,
    )
    im.set_clip_path(clip_patch)

    ax_c.plot(x_zoom, y_zoom, color=SLATE, ls="--", lw=1.35, zorder=4)
    ax_c.scatter([1e3 * w_root_lo, 1e3 * w_root_hi], [0.0, 0.0],
                 s=18, facecolor="white", edgecolor=ROSE_DEEP, lw=1.05, zorder=5)
    ax_c.scatter([1e3 * w_hat_f], [1e4 * lf_v0_hat],
                 marker="X", s=44, color=INK, edgecolor="white", lw=0.65, zorder=6)

    ax_c.text(
        14.0, 1e4 * bound_hat + 0.12, r"$r_\delta^2/(4D)$",
        ha="right", va="bottom", fontsize=7.4, color=ROSE_DEEP,
    )
    ax_c.annotate(
        r"$\mathcal{L}_f V_0(\hat{x}) = +1.46{\times}10^{-4}$",
        xy=(1e3 * w_hat_f, 1e4 * lf_v0_hat - 0.12),
        xytext=(5.4, -1.62),
        ha="center", va="center",
        fontsize=7.3, color=ROSE_DEEP,
        arrowprops=dict(arrowstyle="-|>", color=ROSE_DEEP, lw=0.90, shrinkB=3, mutation_scale=7.5),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFDFD", edgecolor=ROSE_BORDER, lw=0.65),
    )

    ax_c.set_xlim(-3.5, 14.5)
    ax_c.set_ylim(-2.65, 2.72)
    ax_c.set_xticks([0, 5, 10])
    ax_c.set_yticks([-2, 0, 2])
    ax_c.set_xlabel(r"$10^3\,w$", labelpad=2)
    ax_c.set_ylabel(r"$10^4\,\mathcal{L}_f V_0$", labelpad=2)
    ax_c.set_title(r"(c) Zoom near $\hat{x}$", loc="left", pad=4, fontweight="bold", color=INK)

    # ---- Shared top legend ----
    handles = [
        Line2D([], [], color=SLATE, ls="--", lw=1.35, label=r"$V_0$"),
        Line2D([], [], color=LM_DM, ls="-", lw=1.60, label="LM-DM"),
        Line2D([], [], color=LM_DR, ls="-", lw=1.60, label="LM-DR"),
        Line2D([], [], color=INK, marker="X", ls="none", ms=5.5, label=r"Test $\hat{x}$"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.992),
        ncol=4, frameon=False, columnspacing=1.15, handlelength=1.75, handletextpad=0.45,
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / "Fig3_VSG_Mechanism.pdf")
        fig.savefig(out_dir / "Fig3_VSG_Mechanism.png", dpi=400)
    return fig
