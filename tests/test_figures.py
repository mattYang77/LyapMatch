"""Quick checks of the figure scripts and the numbers they print."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import sympy as sp

from lyapmatch.models import build_hybrid_model, build_pll_model, pll_preset
from lyapmatch.models.hybrid import HybridParams, hybrid_presets
from lyapmatch.paths import data_dir
from lyapmatch.visualization import plot_fig3_mechanism, plot_fig4_vsg, plot_fig5_pll, plot_fig6_hybrid, table1
from lyapmatch.visualization._curl import hybrid_curl_defects
from lyapmatch.visualization.fig5_pll import roa_boundary


@pytest.mark.parametrize("plot", [plot_fig3_mechanism, plot_fig4_vsg, plot_fig5_pll, plot_fig6_hybrid])
def test_figure_is_written(plot, tmp_path):
    plot(out_dir=tmp_path)
    assert {p.suffix for p in tmp_path.iterdir()} == {".pdf", ".png"}


def test_table1_matches_paper():
    rows = table1().set_index("D")
    assert rows.loc["5"].tolist() == [5.57, 0.49, -0.05, -0.01, 0.61, 7.52]
    assert rows.loc["325/181"].tolist() == [3.45, 0.88, -0.05, -0.01, 0.58, 4.57]


def test_lossless_case_has_no_gfm_voltage_curl():
    nominal = hybrid_presets(5)["H2_N"]
    lossless = HybridParams(**{**nominal.__dict__, "case_id": "H2_lossless", "R_g": sp.Integer(0), "R_M": sp.Integer(0)})
    clean, full = hybrid_curl_defects(build_hybrid_model(lossless))
    assert clean[1, 2] == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(full, -full.T)


def test_true_roa_boundary_spans_the_plotted_box():
    p = pll_preset("P1")
    curves = roa_boundary(build_pll_model(p.rho, p.alpha, p.beta))
    assert any(y[0].min() < -2.0 and y[0].max() > 2.0 for y in curves)


def test_h2_final_value():
    doc = json.loads((data_dir() / "hybrid" / "h2_summary.json").read_text(encoding="utf-8"))
    assert round(doc["cases"]["H2_N"]["with_row_correction"]["chi_cert_pct"], 1) == 44.1
