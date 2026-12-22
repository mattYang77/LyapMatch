"""Third-order lossy Virtual Synchronous Generator (VSG) model.

Implements the outer-loop GFM synchronization and reactive-power voltage
dynamics from Section II-A and Section IV-A of the IEEE TSTE paper:

    d(delta)/dt = w
    T_E * dE/dt = E_ref - E - k_Q * (Q_e(delta, E) - Q_ref)
    J * dw/dt   = P_m - P_e(delta, E) - D * w
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import sympy as sp

from .base import SystemSpec, make_system_spec

# Common enlarged verification box on (delta, E, w): volume = 6.1 * 2.95 * 8 = 143.96
VSG_ENLARGED_BOX: tuple[tuple[Fraction, Fraction], ...] = (
    (Fraction(-16, 5), Fraction(29, 10)),
    (Fraction(1, 20), Fraction(3, 1)),
    (Fraction(-4, 1), Fraction(4, 1)),
)
VSG_ENLARGED_BOX_VOLUME: float = 143.96


@dataclass(frozen=True)
class VSGParams:
    """Exact rational parameters for the third-order lossy VSG."""

    case_id: str = "vsg_nominal_D5"
    J: sp.Rational = sp.Rational(1)
    D: sp.Rational = sp.Rational(5)
    T_E: sp.Rational = sp.Rational(1, 5)
    k_Q: sp.Rational = sp.Rational(2)
    b_l: sp.Rational = sp.Rational(4, 5)
    g_l: sp.Rational = sp.Rational(1, 10)
    V_g: sp.Rational = sp.Rational(1)
    delta_star: sp.Rational = sp.Rational(1, 10)
    E_star: sp.Rational = sp.Rational(1)
    E_ref: sp.Rational = sp.Rational(1)
    box: tuple[tuple[Fraction, Fraction], ...] = VSG_ENLARGED_BOX


def vsg_preset(case: str = "nominal") -> VSGParams:
    """Return a paper preset for the lossy VSG.

    Args:
        case: Either ``"nominal"`` (``D = 5``) or ``"critical"`` / ``"zeta1"``
            (``D = 325/181``, corresponding to damping ratio ``zeta ~ 1``).
    """
    key = case.strip().lower()
    if key in {"nominal", "d5", "paper_nominal"}:
        return VSGParams(case_id="vsg_nominal_D5", D=sp.Rational(5))
    if key in {"critical", "zeta1", "d325_181", "g_z1.0_rx0.125"}:
        return VSGParams(case_id="vsg_critical_D325_181", D=sp.Rational(325, 181))
    raise ValueError(f"Unknown VSG preset {case!r}; expected 'nominal' or 'critical'.")


def build_vsg_model(
    params: VSGParams | None = None,
    *,
    speed_symbol: str = "omega",
) -> dict[str, Any]:
    """Build exact symbolic dynamics, equilibrium, and ``SystemSpec`` for the lossy VSG.

    Args:
        params: Optional ``VSGParams`` (defaults to nominal ``D = 5``).
        speed_symbol: Symbol name for the angular-frequency deviation (``"omega"``
            matches the frozen certificate expressions; ``"w"`` matches the manuscript text).

    Returns:
        Dictionary containing ``spec``, ``params``, state symbols, power maps
        ``P_e``, ``Q_e``, ``K_Q``, ``F_E``, ``G``, ``D_e``, and ``eq_sub``.
    """
    p = params or vsg_preset("nominal")
    delta, E = sp.symbols("delta E", real=True)
    w = sp.Symbol(speed_symbol, real=True)
    states = (delta, E, w)

    P_e = sp.expand(p.g_l * E**2 + E * p.V_g * (p.b_l * sp.sin(delta) - p.g_l * sp.cos(delta)))
    Q_e = sp.expand(p.b_l * E**2 - E * p.V_g * (p.b_l * sp.cos(delta) + p.g_l * sp.sin(delta)))

    eq_z = {delta: p.delta_star, E: p.E_star}
    P_m = sp.expand(P_e.subs(eq_z))
    Q_ref = sp.expand(Q_e.subs(eq_z) + (p.E_star - p.E_ref) / p.k_Q)

    K_Q = sp.expand(Q_e - Q_ref + (E - p.E_ref) / p.k_Q)
    F_E = sp.expand(-p.k_Q * K_Q / p.T_E)
    G = sp.expand((P_m - P_e) / p.J)
    D_e = sp.Rational(p.D, p.J)

    field = (w, F_E, sp.expand(G - D_e * w))
    eq_sym = {delta: p.delta_star, E: p.E_star, w: sp.Integer(0)}

    # Exact symbolic equilibrium verification
    for f_i in field:
        assert sp.expand(f_i.subs(eq_sym)) == 0, f"Equilibrium residual nonzero: {f_i.subs(eq_sym)}"

    spec: SystemSpec = make_system_spec(
        p.case_id,
        states,
        field,
        p.box,
        eq_sym=eq_sym,
        role="vsg",
        description=f"Third-order lossy VSG (D={p.D}, g_l={p.g_l}, b_l={p.b_l})",
        params={
            "J": p.J,
            "D": p.D,
            "T_E": p.T_E,
            "k_Q": p.k_Q,
            "b_l": p.b_l,
            "g_l": p.g_l,
            "V_g": p.V_g,
            "delta_star": p.delta_star,
            "E_star": p.E_star,
            "E_ref": p.E_ref,
        },
    )

    return {
        "spec": spec,
        "params": p,
        "states": states,
        "delta": delta,
        "E": E,
        "w": w,
        "P_e": P_e,
        "Q_e": Q_e,
        "P_m": P_m,
        "Q_ref": Q_ref,
        "K_Q": K_Q,
        "F_E": F_E,
        "G": G,
        "D_e": D_e,
        "field": field,
        "eq_sym": eq_sym,
        "box_volume": float(
            (p.box[0][1] - p.box[0][0]) * (p.box[1][1] - p.box[1][0]) * (p.box[2][1] - p.box[2][0])
        ),
    }
