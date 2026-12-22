"""Click-to-run scripts for the figures and tables of the paper."""

from __future__ import annotations

from .fig3_mechanism import plot_fig3_mechanism
from .fig4_vsg import plot_fig4_vsg
from .fig5_pll import plot_fig5_pll, plot_pll_sweep_heatmaps
from .fig6_hybrid import plot_fig6_hybrid
from .table1 import table1

__all__ = [
    "plot_fig3_mechanism",
    "plot_fig4_vsg",
    "plot_fig5_pll",
    "plot_fig6_hybrid",
    "plot_pll_sweep_heatmaps",
    "table1",
]
