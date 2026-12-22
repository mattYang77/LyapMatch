# LyapMatch: Analytical Lyapunov Function Construction via Dissipation Matching

![Status](https://img.shields.io/badge/Manuscript-IEEE%20TSTE%20Submission-lightgrey)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Click-to-run scripts for the numerical figures and tables of the manuscript:

> **Analytical Lyapunov Function Construction via Dissipation Matching for Transient Stability Analysis of GFM and GFL Converter Systems**  
> *Authors anonymized during peer review.*

> **Scope.** This repository holds the figure and table scripts, the converter models that they plot, the exact rational coefficients and certified levels, and the numerical results behind the figures. The core code (function construction, coefficient screening and interval certification) is not included yet.

## TODO

- [x] Click-to-run scripts for the numerical figures and tables
- [x] Exact rational coefficients and certified levels
- [ ] **Core code: construction, screening and certification. It will be released as soon as the paper is accepted.**

## Quick Start

Python 3.10 or newer is required. No GPU, MATLAB or commercial solver is needed.

```bash
git clone https://github.com/mattYang77/LyapMatch.git
cd LyapMatch
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/reproduce_all.py
```

The script writes every figure (PDF and PNG) and Table I (CSV) to `outputs/` in under a minute. To see them inline, open `LyapMatch_Reproduction.ipynb` and choose **Restart Kernel and Run All**. In Google Colab, clone the repository and `%cd LyapMatch` first.

## Figures and Tables

| Paper | Content | Script in `lyapmatch/visualization/` | Computed when you run it | Read from file |
|---|---|---|---|---|
| Fig. 3 | Lossy VSG: integration paths, residuals and Lie derivatives | `fig3_mechanism.py` | Everything | None |
| Fig. 4 | Lossy VSG: certified sets of nine methods | `fig4_vsg.py` | 2D sections | Functions, levels, volumes, 3D view |
| Fig. 5 | PLL case P1: certified sets, true ROA and areas | `fig5_pll.py` | Level sets, dissipation field, true ROA | Functions, levels, areas |
| Fig. 6 | Five-state GFL-GFM system | `fig6_hybrid.py` | Curl defects, 2D section, reach of the two earlier functions | Functions, levels, volumes, reach of the final function |
| Table I | Screened VSG coefficients and levels | `table1.py` | None | Coefficients and levels |

Fig. 3 is identical to the printed figure. Figs. 4-6 use the same data as the paper, with a slightly different layout. Figs. 1 and 2 are diagrams, and Figs. 7 and 8 belong to the hardware-in-the-loop section; they have no script here. `outputs/` also receives a supplementary heatmap of the 58-case PLL sweep.

## Repository Layout

```text
LyapMatch/
├── LyapMatch_Reproduction.ipynb   # All figures and tables inline
├── scripts/reproduce_all.py       # All figures and tables from the command line
├── lyapmatch/
│   ├── models/                    # VSG, PLL and GFL-GFM model equations
│   └── visualization/             # One module per figure or table
├── certificates/                  # Exact rational functions, coefficients and levels
├── data/                          # Volumes, sweeps and baseline results
├── tests/                         # Quick checks of the scripts and data
├── outputs/                       # Generated figures and tables
└── PAPER_ARTIFACT_MAP.csv         # Figure and table to file mapping
```

## License

[MIT License](LICENSE). Baseline expressions taken from other publications are included only for comparison, under their original attribution.
