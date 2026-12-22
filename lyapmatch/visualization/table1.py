"""Table I: screened VSG coefficients and certified levels."""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path

import pandas as pd

from lyapmatch.paths import certificates_dir

_COLS = {"a_U": "a_U", "eta_prime": "eta'", "c_ew": "c_ew", "c_qe": "c_qe", "c_qq": "c_qq"}


def table1(*, out_dir: Path | None = None) -> pd.DataFrame:
    """Read the LM-DR coefficients and levels of both damping cases."""
    rows = []
    for damping, name in (("5", "nominal_D5"), ("325/181", "critical_D_325_181")):
        doc = json.loads((certificates_dir() / "vsg" / f"{name}.json").read_text(encoding="utf-8"))
        rec = doc["candidates"]["LM-DR"]
        row = {"D": damping, **{lbl: float(Fraction(rec["exact_params"][key])) for key, lbl in _COLS.items()}}
        rows.append({**row, "c": float(Fraction(rec["level_exact"]))})
    df = pd.DataFrame(rows)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "Table1_VSG_Coefficients.csv", index=False)
    return df
