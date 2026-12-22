"""Mixed GFL-GFM converter system models (4th-order H1 and 5th-order H2).

Implements the exact algebraic phasor network KCL and PLL state transformation
from Section IV-C and Appendix A of the IEEE TSTE paper:

- Parallel GFL (SRF-PLL current source) and GFM (VSG voltage source) at a shared PCC.
- Exact KCL:
      V_PCC = Z_eq * (Y_g * V_g + Y_M * V_M + I_L)
      I_M   = Y_tr * (V_M - V_g) - alpha_M * I_L
- Exact PLL state transformation ``w_L = k_p * phi + k_i * xi`` (globally invertible for k_i > 0):
      d(delta_L)/dt = w_L
      d(w_L)/dt     = k_i * phi + k_p * phi_E * F_E - (-k_p * phi_{delta_L}) * w_L - (-k_p * phi_{delta_M}) * w_M
- Five operating cases (Nominal, High loss, Weak grid, High kp/ki, Low D_M) for
  both 5D H2 (with reactive-power voltage dynamics) and 4D H1 (fixed E = E*).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import sympy as sp

from .base import SystemSpec, make_system_spec


@dataclass(frozen=True)
class HybridParams:
    """Exact rational parameters for the 4D (H1) or 5D (H2) mixed GFL-GFM system."""

    case_id: str
    order: int  # 4 (H1) or 5 (H2)
    label: str
    description: str
    R_g: sp.Rational
    X_g: sp.Rational
    R_M: sp.Rational
    X_M: sp.Rational
    U_g: sp.Rational
    k_p: sp.Rational
    k_i: sp.Rational
    J: sp.Rational
    D_M: sp.Rational
    T_E: sp.Rational
    k_Q: sp.Rational
    delta_L_star: sp.Rational
    delta_M_star: sp.Rational
    E_star: sp.Rational
    E_ref: sp.Rational
    i_q: sp.Rational
    box: tuple[tuple[Fraction, Fraction], ...]
    I_M_max: sp.Rational = sp.Rational(3, 2)
    U_pcc_min: sp.Rational = sp.Rational(7, 10)
    U_pcc_max: sp.Rational = sp.Rational(13, 10)
    E_min: sp.Rational = sp.Rational(7, 10)
    E_max: sp.Rational = sp.Rational(13, 10)


def _hybrid_box(
    dL_star: sp.Rational,
    dM_star: sp.Rational,
    order: int,
    box_mode: str = "wide",
) -> tuple[tuple[Fraction, Fraction], ...]:
    dL0 = Fraction(int(dL_star.p), int(dL_star.q))
    dM0 = Fraction(int(dM_star.p), int(dM_star.q))
    if box_mode == "wide":
        rad = Fraction(2, 1)
        wL_lim, wM_lim = Fraction(6, 1), Fraction(4, 1)
    elif box_mode == "orig":
        rad = Fraction(5, 4)
        wL_lim, wM_lim = Fraction(5, 1), Fraction(3, 1)
    else:
        raise ValueError(f"box_mode must be 'wide' or 'orig', got {box_mode!r}")
    if order == 5:
        return (
            (dL0 - rad, dL0 + rad),
            (dM0 - rad, dM0 + rad),
            (Fraction(7, 10), Fraction(13, 10)),
            (-wL_lim, wL_lim),
            (-wM_lim, wM_lim),
        )
    return (
        (dL0 - rad, dL0 + rad),
        (dM0 - rad, dM0 + rad),
        (-wL_lim, wL_lim),
        (-wM_lim, wM_lim),
    )


def hybrid_presets(order: int = 5, *, box_mode: str = "wide") -> dict[str, HybridParams]:
    """Return the five paper operating cases for H2 (``order=5``) or H1 (``order=4``)."""
    if order not in (4, 5):
        raise ValueError(f"order must be 4 (H1) or 5 (H2), got {order}")
    prefix = "H2" if order == 5 else "H1"
    base = dict(
        order=order,
        R_g=sp.Rational(4, 100),
        X_g=sp.Rational(30, 100),
        R_M=sp.Rational(3, 100),
        X_M=sp.Rational(25, 100),
        U_g=sp.Rational(1),
        k_p=sp.Rational(3),
        k_i=sp.Rational(4),
        J=sp.Rational(1),
        D_M=sp.Rational(4),
        T_E=sp.Rational(1, 5),
        k_Q=sp.Rational(1),
        delta_L_star=sp.Rational(1, 4),
        delta_M_star=sp.Rational(7, 20),
        E_star=sp.Rational(1),
        E_ref=sp.Rational(1),
        i_q=sp.Rational(0),
    )

    def _make(suffix: str, label: str, desc: str, **overrides: Any) -> HybridParams:
        kw = dict(base)
        kw.update(overrides)
        kw["box"] = _hybrid_box(kw["delta_L_star"], kw["delta_M_star"], order, box_mode=box_mode)
        return HybridParams(case_id=f"{prefix}_{suffix}", label=label, description=desc, **kw)

    return {
        f"{prefix}_N": _make("N", "Nominal", "Nominal balanced GFL-GFM parallel operation"),
        f"{prefix}_L": _make(
            "L",
            "High loss",
            "High R/X lossy network (R_g=0.12, R_M=0.10)",
            R_g=sp.Rational(12, 100),
            R_M=sp.Rational(10, 100),
        ),
        f"{prefix}_W": _make(
            "W",
            "Weak grid",
            "Weak grid impedance (Z_g=0.07+j0.50, delta*=(0.35, 0.45))",
            R_g=sp.Rational(7, 100),
            X_g=sp.Rational(50, 100),
            delta_L_star=sp.Rational(7, 20),
            delta_M_star=sp.Rational(9, 20),
        ),
        f"{prefix}_P": _make(
            "P",
            "High kp/ki",
            "High PLL proportional-to-integral gain ratio (k_p=8, k_i=2)",
            k_p=sp.Rational(8),
            k_i=sp.Rational(2),
        ),
        f"{prefix}_D": _make(
            "D",
            "Low D_M",
            "Low GFM virtual damping (D_M=0.5)",
            D_M=sp.Rational(1, 2),
        ),
    }


def compute_network_constants(p: HybridParams) -> dict[str, sp.Rational]:
    """Compute exact rational KCL network parameters ``Z_eq, alpha_g, alpha_M, Y_tr``."""
    Z_g = p.R_g + sp.I * p.X_g
    Z_M = p.R_M + sp.I * p.X_M
    Y_g = sp.simplify(1 / Z_g)
    Y_M = sp.simplify(1 / Z_M)
    Y_sum = sp.simplify(Y_g + Y_M)

    Z_eq = sp.simplify(1 / Y_sum)
    alpha_g = sp.simplify(Y_g / Y_sum)
    alpha_M = sp.simplify(Y_M / Y_sum)
    Y_tr = sp.simplify(1 / (Z_g + Z_M))

    def _re_im(z: sp.Expr) -> tuple[sp.Rational, sp.Rational]:
        r, im = z.as_real_imag()
        return sp.Rational(sp.simplify(r)), sp.Rational(sp.simplify(im))

    R_eq, X_eq = _re_im(Z_eq)
    ag_re, ag_im = _re_im(alpha_g)
    aM_re, aM_im = _re_im(alpha_M)
    g_tr, neg_b_tr = _re_im(Y_tr)
    b_tr = -neg_b_tr

    return {
        "R_eq": R_eq,
        "X_eq": X_eq,
        "ag_re": ag_re,
        "ag_im": ag_im,
        "aM_re": aM_re,
        "aM_im": aM_im,
        "g_tr": g_tr,
        "b_tr": b_tr,
    }


def build_hybrid_model(case_or_params: str | HybridParams = "H2_N") -> dict[str, Any]:
    """Build exact symbolic ODEs, physical constraints, and ``SystemSpec`` for H1 or H2."""
    if isinstance(case_or_params, str):
        key = case_or_params.upper()
        all_cases = {**hybrid_presets(4), **hybrid_presets(5)}
        if key not in all_cases:
            raise ValueError(f"Unknown hybrid case {case_or_params!r}; available: {sorted(all_cases)}")
        p = all_cases[key]
    else:
        p = case_or_params

    net = compute_network_constants(p)
    R_eq, X_eq = net["R_eq"], net["X_eq"]
    ag_re, ag_im = net["ag_re"], net["ag_im"]
    aM_re, aM_im = net["aM_re"], net["aM_im"]
    g_tr, b_tr = net["g_tr"], net["b_tr"]

    dL, dM, wL, wM = sp.symbols("delta_L delta_M w_L w_M", real=True)
    if p.order == 5:
        E_sym: sp.Symbol | None = sp.Symbol("E", real=True)
        E_expr: sp.Expr = E_sym
    else:
        E_sym = None
        E_expr = p.E_star

    th = dM - dL
    th_star = p.delta_M_star - p.delta_L_star
    phi_no_id_star = (
        R_eq * p.i_q
        + p.U_g * (ag_im * sp.cos(p.delta_L_star) - ag_re * sp.sin(p.delta_L_star))
        + p.E_star * (aM_im * sp.cos(th_star) + aM_re * sp.sin(th_star))
    )
    i_d_expr = sp.expand(-phi_no_id_star / X_eq)

    u0 = X_eq * i_d_expr + R_eq * p.i_q
    phi = (
        u0
        + p.U_g * (ag_im * sp.cos(dL) - ag_re * sp.sin(dL))
        + E_expr * (aM_im * sp.cos(th) + aM_re * sp.sin(th))
    )

    c_P = aM_re * i_d_expr - aM_im * p.i_q
    c_Q = -(aM_re * p.i_q + aM_im * i_d_expr)

    P_M = (
        g_tr * E_expr**2
        + E_expr * p.U_g * (b_tr * sp.sin(dM) - g_tr * sp.cos(dM))
        - E_expr * (c_P * sp.cos(th) - c_Q * sp.sin(th))
    )
    Q_M = (
        b_tr * E_expr**2
        - E_expr * p.U_g * (b_tr * sp.cos(dM) + g_tr * sp.sin(dM))
        - E_expr * (c_P * sp.sin(th) + c_Q * sp.cos(th))
    )

    eq_z_sub: dict[sp.Symbol, sp.Expr] = {dL: p.delta_L_star, dM: p.delta_M_star}
    if E_sym is not None:
        eq_z_sub[E_sym] = p.E_star

    P_ref = sp.expand(P_M.subs(eq_z_sub))
    Q_ref = sp.expand(Q_M.subs(eq_z_sub) + (p.E_star - p.E_ref) / p.k_Q)

    assert sp.expand(phi.subs(eq_z_sub)) == 0
    assert sp.expand((P_ref - P_M).subs(eq_z_sub)) == 0

    phi_dL = sp.diff(phi, dL)
    phi_dM = sp.diff(phi, dM)
    D_LL = sp.expand(-p.k_p * phi_dL)
    D_LM = sp.expand(-p.k_p * phi_dM)
    D_MM = sp.Rational(p.D_M, p.J)

    if p.order == 5:
        assert E_sym is not None
        K_Q = Q_M - Q_ref + (E_sym - p.E_ref) / p.k_Q
        F_E: sp.Expr | None = sp.expand(-p.k_Q * K_Q / p.T_E)
        assert sp.expand(F_E.subs(eq_z_sub)) == 0
        phi_E: sp.Expr | None = sp.diff(phi, E_sym)
        G_L = sp.expand(p.k_i * phi + p.k_p * phi_E * F_E)
        G_M = sp.expand((P_ref - P_M) / p.J)
        wL_dot = sp.expand(G_L - D_LL * wL - D_LM * wM)
        wM_dot = sp.expand(G_M - D_MM * wM)
        states: tuple[sp.Symbol, ...] = (dL, dM, E_sym, wL, wM)
        field: tuple[sp.Expr, ...] = (wL, wM, F_E, wL_dot, wM_dot)
        eq_sym = {dL: p.delta_L_star, dM: p.delta_M_star, E_sym: p.E_star, wL: sp.Integer(0), wM: sp.Integer(0)}
        z_indices, v_indices = [0, 1, 2], [3, 4]
    else:
        F_E = None
        phi_E = None
        G_L = sp.expand(p.k_i * phi)
        G_M = sp.expand((P_ref - P_M) / p.J)
        wL_dot = sp.expand(G_L - D_LL * wL - D_LM * wM)
        wM_dot = sp.expand(G_M - D_MM * wM)
        states = (dL, dM, wL, wM)
        field = (wL, wM, wL_dot, wM_dot)
        eq_sym = {dL: p.delta_L_star, dM: p.delta_M_star, wL: sp.Integer(0), wM: sp.Integer(0)}
        z_indices, v_indices = [0, 1], [2, 3]

    # Exact squared PCC voltage |V_PCC|^2 and GFM current |I_M|^2 for physical-limit verification
    u_re = (
        ag_re * p.U_g
        + E_expr * (aM_re * sp.cos(dM) - aM_im * sp.sin(dM))
        + (R_eq * i_d_expr - X_eq * p.i_q) * sp.cos(dL)
        - (X_eq * i_d_expr + R_eq * p.i_q) * sp.sin(dL)
    )
    u_im = (
        ag_im * p.U_g
        + E_expr * (aM_im * sp.cos(dM) + aM_re * sp.sin(dM))
        + (X_eq * i_d_expr + R_eq * p.i_q) * sp.cos(dL)
        + (R_eq * i_d_expr - X_eq * p.i_q) * sp.sin(dL)
    )
    U_pcc_sq = sp.expand(u_re**2 + u_im**2)

    iM_re = (
        g_tr * (E_expr * sp.cos(dM) - p.U_g)
        + b_tr * E_expr * sp.sin(dM)
        - (aM_re * i_d_expr - aM_im * p.i_q) * sp.cos(dL)
        + (aM_im * i_d_expr + aM_re * p.i_q) * sp.sin(dL)
    )
    iM_im = (
        g_tr * E_expr * sp.sin(dM)
        - b_tr * (E_expr * sp.cos(dM) - p.U_g)
        - (aM_im * i_d_expr + aM_re * p.i_q) * sp.cos(dL)
        - (aM_re * i_d_expr - aM_im * p.i_q) * sp.sin(dL)
    )
    I_M_sq = sp.expand(iM_re**2 + iM_im**2)

    # Physical constraint expressions g(z) <= 0
    physical_constraints: list[tuple[str, sp.Expr]] = [
        ("U_pcc_min", sp.expand(p.U_pcc_min**2 - U_pcc_sq)),
        ("U_pcc_max", sp.expand(U_pcc_sq - p.U_pcc_max**2)),
        ("I_M_max", sp.expand(I_M_sq - p.I_M_max**2)),
    ]
    if E_sym is not None:
        physical_constraints.extend([
            ("E_min", sp.expand(p.E_min - E_sym)),
            ("E_max", sp.expand(E_sym - p.E_max)),
        ])

    spec = make_system_spec(
        p.case_id,
        states,
        field,
        p.box,
        eq_sym=eq_sym,
        role=f"hybrid_h{p.order - 3}",
        description=p.description,
    )

    J_mat = np.array(
        [[float(sp.N(sp.diff(f_i, s_j).subs(eq_sym))) for s_j in states] for f_i in field],
        dtype=float,
    )
    eigs = np.linalg.eigvals(J_mat)

    return {
        "spec": spec,
        "params": p,
        "net": net,
        "states": states,
        "field": field,
        "eq_sym": eq_sym,
        "z_indices": z_indices,
        "v_indices": v_indices,
        "dL": dL,
        "dM": dM,
        "E": E_sym,
        "E_expr": E_expr,
        "wL": wL,
        "wM": wM,
        "phi": phi,
        "P_M": P_M,
        "Q_M": Q_M,
        "P_ref": P_ref,
        "Q_ref": Q_ref,
        "i_d": i_d_expr,
        "c_P": c_P,
        "c_Q": c_Q,
        "F_E": F_E,
        "phi_E": phi_E,
        "G_L": G_L,
        "G_M": G_M,
        "D_matrix": sp.Matrix([[D_LL, D_LM], [sp.Integer(0), D_MM]]),
        "U_pcc_sq": U_pcc_sq,
        "I_M_sq": I_M_sq,
        "physical_constraints": physical_constraints,
        "linear_eigenvalues": eigs,
        "box_volume": float(np.prod([float(hi - lo) for lo, hi in p.box])),
    }
