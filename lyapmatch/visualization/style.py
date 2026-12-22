"""Publication-grade IEEE TSTE plotting style and locked semantic palette."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

# Locked IEEE TSTE semantic palette (consistent across Figs. 1-7)
PALETTE = {
    "ink": "#1C242B",
    "slate": "#475569",
    "spine": "#2B2B2B",
    "grid": "#D8DEE6",
    "lm_dm": "#2878B5",
    "lm_dm_edge": "#1B5582",
    "lm_dr": "#C82423",
    "lm_dr_edge": "#8E1615",
    "lm_dr_orig": "#E06A4E",
    "lm_dr_orig_edge": "#B8472A",
    "luo": "#B07A00",
    "luo_fill": "#DDB558",
    "alberto": "#2E8B57",
    "alberto_fill": "#76B792",
    "strong_q": "#5C6BC0",
    "strong_q_fill": "#8B95D6",
    "consal": "#4A4A4A",
    "consal_fill": "#D8DEE4",
    "sos": "#D9822B",
    "sos_edge": "#B86618",
    "sos_fill": "#F7E5D0",
    "teal": "#0F766E",
    "amber": "#C46812",
    "indigo": "#4E5EB8",
    "neg_damp_fill": "#F2DED8",
    "neg_damp_edge": "#C98A7B",
    "ding_union": "#2F3640",
}

IEEE_SINGLE_COL_IN = 3.50
IEEE_DOUBLE_COL_IN = 7.16


def apply_ieee_style(base_font_size: float = 9.0) -> None:
    """Apply clean Times/STIX serif typography and crisp IEEE Transactions styling."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base_font_size,
        "axes.labelsize": base_font_size + 0.2,
        "axes.titlesize": base_font_size + 0.6,
        "axes.titleweight": "bold",
        "axes.labelweight": "normal",
        "xtick.labelsize": base_font_size - 0.6,
        "ytick.labelsize": base_font_size - 0.6,
        "legend.fontsize": base_font_size - 0.6,
        "axes.linewidth": 0.78,
        "xtick.major.width": 0.72,
        "ytick.major.width": 0.72,
        "xtick.minor.width": 0.50,
        "ytick.minor.width": 0.50,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "butt",
        "hatch.linewidth": 0.55,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.usetex": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def style_axes(ax: plt.Axes, *, gx: bool = True, gy: bool = True, top: bool = True, right: bool = True) -> None:
    """Apply crisp spines, inward ticks, and light dashed grid lines to an Axes."""
    for side, vis in (("top", top), ("right", right), ("bottom", True), ("left", True)):
        ax.spines[side].set_visible(vis)
        ax.spines[side].set_color(PALETTE["spine"])
        ax.spines[side].set_linewidth(0.78)
    ax.tick_params(colors=PALETTE["ink"], top=top, right=right, length=3.0, pad=3.0)
    if gx or gy:
        axis = "both" if (gx and gy) else ("x" if gx else "y")
        ax.grid(
            True,
            which="major",
            axis=axis,
            color=PALETTE["grid"],
            linestyle=(0, (2.8, 2.2)),
            linewidth=0.48,
            zorder=0,
        )


def save_figure(
    fig: plt.Figure,
    stem: str,
    out_dir: Path,
    *,
    png_dpi: int = 300,
    pdf_dpi: int = 600,
) -> dict[str, Path]:
    """Export a figure as both publication PDF (vector) and high-resolution PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, dpi=pdf_dpi, bbox_inches="tight", facecolor="white", metadata={"CreationDate": None})
    fig.savefig(png_path, dpi=png_dpi, bbox_inches="tight", facecolor="white")
    return {"pdf": pdf_path, "png": png_path}
