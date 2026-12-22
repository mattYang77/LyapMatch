#!/usr/bin/env python3
"""Draw the figures and Table I of the paper."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lyapmatch.paths import outputs_dir
from lyapmatch.visualization import (
    plot_fig3_mechanism,
    plot_fig4_vsg,
    plot_fig5_pll,
    plot_fig6_hybrid,
    plot_pll_sweep_heatmaps,
    table1,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the figures and Table I of the paper.")
    parser.add_argument("--out", type=Path, default=outputs_dir(), help="Output directory (default: outputs/)")
    parser.add_argument("--no-prerendered-3d", action="store_true", help="Use pure-Matplotlib 3D fallback for Fig. 4(a)")
    args = parser.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    t_all = perf_counter()

    steps = [
        ("Fig. 3 (VSG mechanism)", lambda: plot_fig3_mechanism(out_dir=out)),
        ("Fig. 4 (certified VSG sets)", lambda: plot_fig4_vsg(use_prerendered_3d=not args.no_prerendered_3d, out_dir=out)),
        ("Fig. 5 (PLL case P1)", lambda: plot_fig5_pll(out_dir=out)),
        ("Fig. 6 (GFL-GFM system)", lambda: plot_fig6_hybrid(out_dir=out)),
        ("Supplement (PLL sweep)", lambda: plot_pll_sweep_heatmaps(out_dir=out)),
    ]

    for name, fn in steps:
        t0 = perf_counter()
        fig = fn()
        plt.close(fig)
        print(f"[OK] {name} ({perf_counter() - t0:.2f}s)")

    print(table1(out_dir=out).to_string(index=False))
    print("[OK] Table I")
    print(f"\nAll figures exported to {out} in {perf_counter() - t_all:.2f}s.")


if __name__ == "__main__":
    main()
