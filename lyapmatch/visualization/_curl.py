"""Curl defects of the target gradient plotted in Fig. 6(a) (Eq. (10) of the paper)."""

from __future__ import annotations

from typing import Any

import numpy as np
import sympy as sp


def hybrid_curl_defects(model: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``K_ab = d p_a/d z_b - d p_b/d z_a`` at the equilibrium for ``H = I``.

    Returns the matrix without and with the voltage chain-rule term of the PLL row.
    """
    p = model["params"]
    z = (model["dL"], model["dM"], model["E"])
    eq = {z[0]: p.delta_L_star, z[1]: p.delta_M_star, z[2]: p.E_star}
    p_M = -model["G_M"]
    p_E = sp.together(-(p.T_E / (p.J * p.k_Q * z[2])) * model["F_E"])

    def _curl(p_L: sp.Expr) -> np.ndarray:
        g = (p_L, p_M, p_E)
        return np.array([[float(sp.N((sp.diff(g[a], z[b]) - sp.diff(g[b], z[a])).subs(eq))) for b in range(3)] for a in range(3)])

    return _curl(-p.k_i * model["phi"]), _curl(-model["G_L"])
