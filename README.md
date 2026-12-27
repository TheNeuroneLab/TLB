<h1 align="center">The Length of a Backtest Search</h1>

<p align="center"><em>Pricing Parameter Sweeps by Geometry</em></p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#price-your-own-sweep">Price your own sweep</a> ·
  <a href="#repository-guide">Repository guide</a> ·
  <a href="#full-reproduction">Full reproduction</a>
</p>

---

A backtest found by searching over parameters must be judged against the size of the search. The usual count of trials depends on how finely the grid is drawn. This repository prices a sweep by the length of the curve that its profit streams trace on a sphere, which does not depend on the grid and, for common trading rules, is known before any data are seen.

For a momentum rule whose half-life is tuned from $h_1$ to $h_2$ the length is $\ell=\frac12\ln(h_2/h_1)$, and the chance that the best $t$-ratio exceeds a hurdle $c$ without any skill is at most

$$\bar\Phi(c)+\frac{\ell}{2\pi}e^{-c^2/2}.$$

## Quick start

Rebuild the tables and figures from the [committed results](results/). No market data are needed. Tested with Python 3.15.

```bash
python3.15 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cd code && ../.venv/bin/python 10_exhibits.py
```

The script writes 17 figures (TikZ/pgfplots) and 6 tables (LaTeX) to `output/`, one file each. They are fragments that rely on the macros and styles of the paper's preamble.

## Price your own sweep

Run from `code/`. The correlations between neighbouring configurations are the only input.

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

## Repository guide

| Path | Contents |
| --- | --- |
| [`code/geometry.py`](code/geometry.py) | The prices: length, roughness, hurdles, equivalent trials |
| [`code/screen.py`](code/screen.py) | The screening bound for any finite set of configurations |
| [`code/kernels.py`](code/kernels.py), [`kernels3.py`](code/kernels3.py), [`nested2.py`](code/nested2.py) | Compiled sweeps, simulated return processes, sign randomisation |
| [`code/fe.py`](code/fe.py) | Within market and period regressions with a wild cluster bootstrap |
| [`code/10_exhibits.py`](code/10_exhibits.py), [`figs4.py`](code/figs4.py), [`figs5.py`](code/figs5.py) | Tables and figures |
| [`results/`](results/) | Outputs behind the tables and figures: simulation summaries and one row of test statistics per market sweep |
| [`checksums/`](checksums/) | SHA-256 of the committed results and of the input data used in the paper |

<details>
<summary>Analysis script index</summary>

| Analysis | Scripts |
| --- | --- |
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

## Full reproduction

```bash
PYTHON="$PWD/.venv/bin/python" bash code/run_all.sh
```

The script downloads the data, runs every study and rebuilds the exhibits. Expect about 20 to 30 minutes on eight cores, plus the downloads. It overwrites the files in `results/`.

| Input | Source |
| --- | --- |
| Industry, size and value, and regional portfolios | [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) |
| Currencies, commodity futures, equity indices, cryptocurrencies, stocks, exchange-traded funds | Yahoo Finance, up to December 2025 |

Market data are not redistributed here. Both providers revise their files, so a new download can differ from the one used in the paper; compare it with [`checksums/data.sha256`](checksums/data.sha256). To check the committed results:

```bash
shasum -a 256 -c checksums/results.sha256
```
