"""Second-order normalized and physical SRF-PLL synchronization model.

Implements the nonlinear phase-locked loop dynamics from Section II-A and
Section IV-B of the IEEE TSTE paper:

    dq/dt = w
    dw/dt = -R(q) - d(q) * w
    R(q)  = sin(q + delta*) - rho,     delta* = arcsin(rho)
    d(q)  = alpha + beta * cos(q + delta*)
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any

import sympy as sp

from .base import SystemSpec, make_system_spec

# Common study box on (q, w): area = 4.3 * 5.5 = 23.65
PLL_STUDY_BOX: tuple[tuple[Fraction, Fraction], ...] = (
    (Fraction(-2, 1), Fraction(23, 10)),
    (Fraction(-5, 2), Fraction(3, 1)),
)
PLL_STUDY_AREA: float = 23.65


@dataclass(frozen=True)
class PLLParams:
    """Exact rational parameters for the normalized second-order PLL."""

    case_id: str
    rho: Fraction
    alpha: Fraction
    beta: Fraction
    h: Fraction = Fraction(1, 2)
    box: tuple[tuple[Fraction, Fraction], ...] = PLL_STUDY_BOX


def pll_preset(case: str = "P1") -> PLLParams:
    """Return a representative PLL preset from the IEEE TSTE paper.

    Args:
        case: One of ``"P1"`` (main paper case: ``rho=0.5, alpha=-0.4, beta=2``),
            ``"benchmark"`` / ``"r0d4_b1d0_abp0d0"`` (``rho=0.4, alpha=0, beta=1``),
            ``"P2"`` (``rho=0.4, alpha=-0.6, beta=2``), or
            ``"P3"`` (``rho=0.4, alpha=-0.2, beta=1``).
    """
    key = case.strip().lower()
    if key in {"p1", "finea_r0d5_b2d0_abm0d2"}:
        return PLLParams("fineA_r0d5_b2d0_abm0d2", Fraction(1, 2), Fraction(-2, 5), Fraction(2, 1))
    if key in {"benchmark", "b1", "r0d4_b1d0_abp0d0"}:
        return PLLParams("r0d4_b1d0_abp0d0", Fraction(2, 5), Fraction(0, 1), Fraction(1, 1))
    if key in {"p2", "finea_r0d4_b2d0_abm0d3"}:
        return PLLParams("fineA_r0d4_b2d0_abm0d3", Fraction(2, 5), Fraction(-3, 5), Fraction(2, 1))
    if key in {"p3", "r0d4_b1d0_abm0d2"}:
        return PLLParams("r0d4_b1d0_abm0d2", Fraction(2, 5), Fraction(-1, 5), Fraction(1, 1))
    raise ValueError(f"Unknown PLL preset {case!r}; expected 'P1', 'benchmark', 'P2', or 'P3'.")


def pll_physical_parameters(
    rho: float,
    alpha: float,
    beta: float,
    *,
    V_g: float = 1.0,
    omega_s: float = 20.0,
    L_g: float = 0.2,
) -> dict[str, Any]:
    """Invert normalized ``(rho, alpha, beta)`` to physical SRF-PLL parameters.

    Uses the exact relations from Section II-A:
        1/m = 1 - alpha*beta,  L_g*i_d = -alpha*V_g/omega_s,
        k_p = m*beta*omega_s/V_g,  k_i = m*omega_s^2/V_g,  u_0 = rho*V_g.

    Parameters with ``alpha*beta >= 1`` imply ``1/m <= 0`` and are flagged as
    not physically realizable with positive ``(m, k_p, k_i, V_g)``.
    """
    inv_m = 1.0 - alpha * beta
    if inv_m <= 1e-12:
        return {
            "physically_realizable_pos_m": False,
            "m": None,
            "k_p": None,
            "k_i": None,
            "L_g_i_d": -alpha * V_g / omega_s,
            "i_d": (-alpha * V_g / omega_s) / L_g,
            "u_0": rho * V_g,
            "note": "alpha*beta >= 1 implies 1/m = 1 - alpha*beta <= 0 (unrealizable for positive m, k_p, k_i).",
        }
    m = 1.0 / inv_m
    return {
        "physically_realizable_pos_m": True,
        "m": m,
        "k_p": m * beta * omega_s / V_g,
        "k_i": m * (omega_s**2) / V_g,
        "L_g_i_d": -alpha * V_g / omega_s,
        "i_d": (-alpha * V_g / omega_s) / L_g,
        "u_0": rho * V_g,
        "note": f"Exact physical inversion at V_g={V_g}, omega_s={omega_s}, L_g={L_g}.",
    }


def build_pll_model(
    rho: Fraction | float | str,
    alpha: Fraction | float | str,
    beta: Fraction | float | str,
    *,
    case_id: str | None = None,
    box: tuple[tuple[Fraction, Fraction], ...] = PLL_STUDY_BOX,
) -> dict[str, Any]:
    """Build exact symbolic expressions, negative-damping bands, and ``SystemSpec`` for the PLL."""
    rho_q = Fraction(rho) if not isinstance(rho, float) else Fraction(rho).limit_denominator(10**6)
    alpha_q = Fraction(alpha) if not isinstance(alpha, float) else Fraction(alpha).limit_denominator(10**6)
    beta_q = Fraction(beta) if not isinstance(beta, float) else Fraction(beta).limit_denominator(10**6)

    q, w = states = sp.symbols("q w", real=True)
    rho_s = sp.Rational(rho_q.numerator, rho_q.denominator)
    alpha_s = sp.Rational(alpha_q.numerator, alpha_q.denominator)
    beta_s = sp.Rational(beta_q.numerator, beta_q.denominator)

    delta_star = sp.asin(rho_s)
    cos_ds = sp.sqrt(1 - rho_s**2)
    R = sp.sin(q + delta_star) - rho_s
    d = alpha_s + beta_s * sp.cos(q + delta_star)
    Phi = cos_ds - sp.cos(q + delta_star) - rho_s * q
    A = alpha_s * q + beta_s * R
    Z = w + A

    spec = make_system_spec(
        case_id or f"PLL_r{rho_q}_a{alpha_q}_b{beta_q}",
        states,
        (w, -R - d * w),
        box,
        eq_sym={q: sp.S.Zero, w: sp.S.Zero},
        role="pll",
        description=f"Normalized SRF-PLL (rho={rho_q}, alpha={alpha_q}, beta={beta_q})",
        params={"rho": rho_s, "alpha": alpha_s, "beta": beta_s},
    )

    rho_f, alpha_f, beta_f = float(rho_q), float(alpha_q), float(beta_q)
    ds_f = math.asin(rho_f)
    cos_ds_f = math.sqrt(1.0 - rho_f**2)
    d_star_f = alpha_f + beta_f * cos_ds_f
    q_uep_r = math.pi - 2.0 * ds_f
    q_uep_l = -math.pi - 2.0 * ds_f

    ratio = -alpha_f / beta_f
    if abs(ratio) < 1.0:
        theta_d = math.acos(ratio)
        neg_damp_l: float | None = -theta_d - ds_f
        neg_damp_r: float | None = theta_d - ds_f
    else:
        theta_d = None
        neg_damp_l = None
        neg_damp_r = None

    return {
        "spec": spec,
        "states": states,
        "q": q,
        "w": w,
        "rho_q": rho_q,
        "alpha_q": alpha_q,
        "beta_q": beta_q,
        "rho_s": rho_s,
        "alpha_s": alpha_s,
        "beta_s": beta_s,
        "delta_star": delta_star,
        "cos_ds": cos_ds,
        "R": R,
        "d": d,
        "Phi": Phi,
        "A": A,
        "Z": Z,
        "rho_f": rho_f,
        "alpha_f": alpha_f,
        "beta_f": beta_f,
        "delta_star_f": ds_f,
        "cos_ds_f": cos_ds_f,
        "d_star_f": d_star_f,
        "q_uep_r": q_uep_r,
        "q_uep_l": q_uep_l,
        "saddle_in_box": (float(box[0][0]) <= q_uep_r <= float(box[0][1])),
        "neg_damp_l": neg_damp_l,
        "neg_damp_r": neg_damp_r,
        "physical": pll_physical_parameters(rho_f, alpha_f, beta_f),
        "box_area": float((box[0][1] - box[0][0]) * (box[1][1] - box[1][0])),
    }
