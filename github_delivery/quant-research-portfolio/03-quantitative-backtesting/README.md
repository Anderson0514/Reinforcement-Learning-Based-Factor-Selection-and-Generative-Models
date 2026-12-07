# Quantitative Backtesting and Factor Evaluation

A compact public implementation of a three-mode, walk-forward research evaluation framework. Selected generic inference routines (HAC, stationary bootstrap, drawdown, FDR) are taken from the existing backtest source; the simulator is a narrower standalone demonstration, not the original end-to-end evaluator.

## Research modes

| Mode | Output |
|---|---|
| `panel` | Cross-sectional rank IC, dollar-neutral rank portfolio, net returns |
| `single_entity` | Directional trading on one price series; temporal score/return rank correlation |
| `single_series` | Temporal prediction association only; no fictional tradable return |

Both next-open and next-close execution variants are implemented for tradable modes. A score at t is executed at t+1 and exited/rebalanced at t+2, with the same price type. Validation direction is frozen; boundary labels are purged. Each fold starts and ends flat; liquidation cost is included. Gross absolute traded weight, drift and proportional costs are modeled. No market impact, borrowing fees, delisting, corporate actions or real fills are simulated.

![Synthetic wealth](results/wealth.png)

## Results

[`results/metrics.csv`](results/metrics.csv) records both execution variants, net/gross Sharpe, drawdown, HAC and block-bootstrap diagnostics. The synthetic panel has deliberately injected predictive dependence, so Sharpe and IC are **not** estimates of real market performance. Single-series output has no Sharpe. Review [methods](docs/methods.md) and [`tests/`](tests/).

## Quick start

From this project directory with Python 3.11/3.12:

```bash
python -m pip install -r requirements.txt
python -m examples.demo
python -m pytest -q tests
```

See the committed `results/` for synthetic example outputs. Public demos were prepared with AI assistance; review the [portfolio provenance](../NOTICE.md) before reuse.
