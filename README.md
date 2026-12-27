<div align="center">

# The Length of a Backtest Search

### Pricing Parameter Sweeps by Geometry

Replication code for prices, simulations, market tests, tables and figures

![Python](https://img.shields.io/badge/Python-3.15-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.5-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Numba](https://img.shields.io/badge/Numba-0.68-00A3E0?style=for-the-badge&logo=numba&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.18-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.1-150458?style=for-the-badge&logo=pandas&logoColor=white)

![Data](https://img.shields.io/badge/data-public_sources-2E7D32?style=flat-square)
![API key](https://img.shields.io/badge/API_key-not_required-2E7D32?style=flat-square)
![Hardware](https://img.shields.io/badge/hardware-CPU_only-455A64?style=flat-square)
![Exhibits](https://img.shields.io/badge/exhibits-17_figures_·_6_tables-6A1B9A?style=flat-square)

[Overview](#overview) · [Key results](#key-results) · [Quick start](#quick-start) · [Price your own sweep](#price-your-own-sweep) · [Pipeline](#pipeline) · [Full replication](#full-replication) · [Repository layout](#repository-layout) · [Data](#data-sources)

</div>

---

## Overview

A backtest found by searching over parameters must be judged against the size of the search. The usual measure, the number of trials, depends on how finely the grid is drawn: testing every day between a week and a year is charged far more than testing five horizons in the same range, although luck has almost the same chances.

This repository prices the search itself. Scaled to unit length, the profit stream of each configuration is a point on a sphere, and a sweep is a curve. If the curve has length $\ell$, the chance that the best $t$-ratio exceeds a hurdle $c$ without any skill is at most

```math
\bar\Phi(c)+\frac{\ell}{2\pi}\,e^{-c^2/2},
\qquad
\ell=\tfrac12\ln\frac{h_2}{h_1}\ \text{ for a momentum half-life tuned from } h_1 \text{ to } h_2 .
```

> [!NOTE]
> The length does not grow when the grid is refined, and for common trading rules it is known **before** any data are seen. A hurdle can therefore be announced, and a search designed, in advance.

| Tool | Use it for |
|:--|:--|
| **Length price** | Rules whose profits change smoothly with the parameter, such as proportional momentum |
| **Rough price** | Rules that jump, such as binary positions, lookback windows, entry thresholds and start dates |
| **Screening price** | A guaranteed bound for any finite set of configurations, with or without an order |
| **Ledger** | Several searches at once: prices add up |

## Key results

**What a sweep costs.** One-sided 5% hurdles for the best $t$-ratio of a sweep from a week to a year (5 to 250 days), in the limit of a fine grid:

| Rule | Worth, in independent trials at $c=3$ | Geometric hurdle | Bonferroni, every day |
|:--|--:|--:|--:|
| Momentum, proportional positions | 3.6 | **2.12** | 3.54 |
| Momentum, binary positions | 13.2 | **2.59** | 3.54 |
| Lookback, proportional positions | 19.6 | **2.75** | 3.54 |

**What refining the grid does.** Power to detect skill worth a $t$-ratio of three, proportional momentum:

| Method | 5 half-lives | 2,561 half-lives |
|:--|--:|--:|
| **Geometric price** | 87% | **87%** |
| Deflated Sharpe Ratio, nominal number of trials | 79% | 41% |
| Bonferroni | 80% | 17% |

**Does it hold on market data?** In 9,354 sweeps on 398 return series, verdicts of the geometric price agree with an exact randomisation test with a Cohen's kappa of **0.95**, against 0.63 for Bonferroni.

## Quick start

> [!TIP]
> The quick start uses the committed results. It needs no market data and no downloads beyond the Python packages.

**1. Clone and install**

```bash
git clone https://github.com/TheNeuroneLab/TLB.git
cd TLB
python3.15 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

**2. Rebuild the tables and figures**

```bash
cd code
../.venv/bin/python 10_exhibits.py
```

The script writes 17 figures (TikZ/pgfplots) and 6 tables (LaTeX) to `output/`, one file each. They are fragments that rely on the macros and styles of the paper's preamble.

## Price your own sweep

The correlations between the profits of neighbouring configurations are the only input. Run from `code/`:

```python
import numpy as np
from geometry import length, p_length, p_hw, p_rough, solve

half_lives = np.geomspace(5, 250, 246)            # a week to a year
u = np.arctanh(0.5 ** (1 / half_lives))
rho = 1 / np.cosh(np.diff(u))                     # proportional positions; or measure it from your own profits
rho_binary = 2 / np.pi * np.arcsin(rho)           # only the sign of the signal is traded

print(length(rho))                                # 1.96 radians
print(solve(lambda c: p_hw(c, rho)))              # 2.12, the 5% hurdle for the best t-ratio
print(solve(lambda c: p_length(c, length(rho))))  # 2.12, the same on any grid in this range
print(solve(lambda c: p_rough(c, 1 - rho_binary)))  # 2.52 with binary positions
print(p_hw(2.6, rho))                             # 0.015, adjusted p-value of a best t-ratio of 2.6
```

> [!IMPORTANT]
> Charge the range that was **searched**, not the range that is reported. If the searched range cannot be documented, charge the customary range of the parameter. For proportional rules on past returns, add the finite-sample bias back to each $t$-ratio before taking the maximum; see [`code/11_bias.py`](code/11_bias.py).

## Pipeline

```mermaid
flowchart LR
    A["Public data<br/>French library, Yahoo Finance"] --> B["Daily returns<br/>data/"]
    P["Prices<br/>length, roughness, screening"] --> C["Simulations<br/>error rates and power"]
    P --> D["Market sweeps<br/>exact sign randomisation"]
    P --> E["Search design<br/>range, sample, allocation"]
    B --> D
    D --> F["Next-window tests<br/>within market and period"]
    C --> G["results/"]
    D --> G
    E --> G
    F --> G
    G --> H["Tables and figures<br/>output/"]

    classDef data fill:#E3F2FD,stroke:#1565C0,color:#0D47A1
    classDef work fill:#FFF8E1,stroke:#F9A825,color:#5D4037
    classDef out fill:#E8F5E9,stroke:#2E7D32,color:#1B5E20
    class A,B data
    class P,C,D,E,F work
    class G,H out
```

## Full replication

```bash
PYTHON="$PWD/.venv/bin/python" bash code/run_all.sh
```

The script downloads the data, runs every study and rebuilds the exhibits. Expect about 20 to 30 minutes on eight cores, plus the downloads.

> [!WARNING]
> A full run overwrites the files in `results/`. Both data providers revise their files, so new downloads can differ from those used in the paper.

Verify the committed results, or compare your data files with those used in the paper:

```bash
shasum -a 256 -c checksums/results.sha256
shasum -a 256 -c checksums/data.sha256      # after downloading the data
```

## Repository layout

```text
TLB/
├── code/
│   ├── geometry.py          prices: length, roughness, hurdles, equivalent trials
│   ├── screen.py            screening bound for any finite set of configurations
│   ├── kernels*.py          compiled sweeps, return processes, sign randomisation
│   ├── fe.py                within market and period regressions, wild cluster bootstrap
│   ├── 00_ … 42_*.py        numbered studies; run_all.sh gives the order
│   ├── 10_exhibits.py       tables and figures (with figs4.py, figs5.py)
│   ├── get_french.sh        download of the French portfolio files
│   └── run_all.sh           full replication
├── results/                 simulation summaries and test statistics per market sweep
├── checksums/               SHA-256 of the results and of the input data
└── requirements.txt         pinned dependencies
```

<details>
<summary><b>Analysis script index</b></summary>

<br/>

| Analysis | Scripts |
|:--|:--|
| Data | `get_french.sh`, `00`, `13_holdout_data`, `34` |
| Error rates and power against other corrections | `01`, `02`, `12`, `17`, `39` |
| Sweeps over two parameters | `03` |
| Six markets with exact sign randomisation | `04`, `05`, `09` |
| Theory checks in the Gaussian limit, price list | `06`, `07`, `08`, `19` |
| Finite-sample bias of the $t$-ratio | `11` |
| Markets set aside, changes of settings | `13_holdout` |
| Other kinds of search | `14` |
| Independent second implementation | `15` |
| Next-window performance and trading costs | `16`, `32` |
| Refinement, start dates, blends, return processes, sample length | `20`–`25` |
| Screening bound, directional rules, lookbacks and crossovers | `30`, `31`, `41` |
| Searching widely and reporting narrowly | `33` |
| Skipped day, weekly returns, large caps, ETFs, futures, data from 1926 | `35`, `36` |
| Sharpe ratio of the selected rule, allocation decision | `37`, `38` |
| Agreement with the exact test | `40` |
| Data for tables and figures, exhibits | `42`, `10` |
| Compare two sets of results | `18` |

</details>

## Data sources

| Source | Series | Access |
|:--|:--|:--|
| [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | Industry, size and value, and regional equity portfolios | `code/get_french.sh` |
| Yahoo Finance | Currencies, commodity futures, equity indices, cryptocurrencies, stocks and exchange-traded funds, up to December 2025 | `code/00_data.py`, `13_holdout_data.py`, `34_tradable_data.py` |

Market data are not redistributed here. The code is meant for research and is not investment advice.

---

<div align="center">

**[TheNeuroneLab](https://github.com/TheNeuroneLab)** · Questions and bug reports: [open an issue](https://github.com/TheNeuroneLab/TLB/issues)

</div>
