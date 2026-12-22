"""Self-contained dynamical system specification for the plotted models."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
from typing import Callable

import numpy as np
import sympy as sp


@dataclass(frozen=True)
class SystemSpec:
    """Self-contained symbolic dynamical system specification.

    Attributes:
        system_id: Unique human-readable identifier for the system/operating point.
        states: Tuple of real SymPy state symbols ``(x_1, ..., x_n)``.
        state_names: Tuple of string names corresponding to ``states``.
        field: Tuple of SymPy expressions for ``dx/dt = f(x)``.
        eq: Floating-point equilibrium state ``x*``.
        eq_sym: Mapping from each state symbol to its exact symbolic equilibrium value.
        box: Study/verification box ``((lo_1, hi_1), ..., (lo_n, hi_n))`` using exact
            ``Fraction`` or ``float`` endpoints.
        h_scale: Characteristic half-width per coordinate around ``eq``.
        dynamics_hash: SHA-256 fingerprint of state names, vector field, and equilibrium.
        role: Optional descriptive role (e.g., ``"vsg"``, ``"pll"``, ``"hybrid_h2"``).
        description: Optional physical description of the model.
        params: Optional dictionary of exact symbolic parameters.
    """

    system_id: str
    states: tuple[sp.Symbol, ...]
    state_names: tuple[str, ...]
    field: tuple[sp.Expr, ...]
    eq: tuple[float, ...]
    eq_sym: dict[sp.Symbol, sp.Expr]
    box: tuple[tuple[float | Fraction, float | Fraction], ...]
    h_scale: tuple[float, ...]
    dynamics_hash: str
    role: str = "model"
    split: str = "open_source"
    sector_state_idx: int = -1
    description: str = ""
    params: dict[str, sp.Expr] | None = None

    @property
    def dim(self) -> int:
        return len(self.states)

    def make_field_evaluator(self) -> Callable[[np.ndarray], np.ndarray]:
        """Return a vectorized NumPy evaluator mapping ``X (N, n) -> f(X) (N, n)``."""
        funcs = [sp.lambdify(self.states, sp.sympify(f), "numpy") for f in self.field]
        d = self.dim

        def _eval(X: np.ndarray) -> np.ndarray:
            arr = np.asarray(X, dtype=np.float64)
            squeeze = arr.ndim == 1
            if squeeze:
                arr = arr[None, :]
            cols = [arr[:, i] for i in range(d)]
            out = np.empty((arr.shape[0], d), dtype=np.float64)
            for j, fn in enumerate(funcs):
                val = np.asarray(fn(*cols), dtype=np.float64)
                if val.ndim == 0:
                    val = np.full(arr.shape[0], float(val), dtype=np.float64)
                out[:, j] = val
            return out[0] if squeeze else out

        return _eval




def compute_dynamics_hash(
    state_names: tuple[str, ...],
    field: tuple[sp.Expr, ...],
    eq: tuple[float, ...],
) -> str:
    """Compute a deterministic SHA-256 fingerprint of a symbolic dynamical system."""
    payload = "|".join(
        [
            ",".join(state_names),
            ";".join(sp.srepr(sp.sympify(f)) for f in field),
            ",".join(f"{v:.12g}" for v in eq),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_system_spec(
    system_id: str,
    states: tuple[sp.Symbol, ...],
    field: tuple[sp.Expr, ...],
    box: tuple[tuple[float | Fraction, float | Fraction], ...],
    *,
    eq: tuple[float, ...] | None = None,
    eq_sym: dict[sp.Symbol, sp.Expr] | None = None,
    role: str = "model",
    description: str = "",
    params: dict[str, sp.Expr] | None = None,
) -> SystemSpec:
    """Construct a validated ``SystemSpec`` from symbolic dynamics and exact box bounds."""
    field_exprs = tuple(sp.sympify(f) for f in field)
    if eq_sym is None:
        if eq is None:
            eq_sym_eff = {s: sp.Integer(0) for s in states}
        else:
            eq_sym_eff = {s: sp.nsimplify(val, rational=True) for s, val in zip(states, eq)}
    else:
        eq_sym_eff = {s: sp.sympify(v) for s, v in eq_sym.items()}

    eq_num = (
        tuple(float(sp.N(eq_sym_eff[s])) for s in states)
        if eq is None
        else tuple(float(v) for v in eq)
    )
    state_names = tuple(str(s) for s in states)
    h_scale = tuple(
        max(abs(float(hi) - eq_i), abs(eq_i - float(lo)), 0.25)
        for (lo, hi), eq_i in zip(box, eq_num)
    )
    dyn_hash = compute_dynamics_hash(state_names, field_exprs, eq_num)
    return SystemSpec(
        system_id=system_id,
        states=tuple(states),
        state_names=state_names,
        field=field_exprs,
        eq=eq_num,
        eq_sym=eq_sym_eff,
        box=tuple((lo, hi) for lo, hi in box),
        h_scale=h_scale,
        dynamics_hash=dyn_hash,
        role=role,
        sector_state_idx=len(states) - 1,
        description=description or f"Dynamical system {system_id}",
        params=None if params is None else dict(params),
    )
