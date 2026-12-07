# Quantitative Research Portfolio | 張家榕

Graduate student in Finance at National Central University, with an undergraduate background in Economics. My research interests include quantitative trading, financial econometrics, machine learning and time-series analysis. I participated in a WorldQuant team competition (third place) and TMBA quantitative trading activities.

This portfolio presents selected research directions through reproducible public demonstrations. I focus on the whole research process: point-in-time data, chronological validation, factor evaluation, statistical inference and risk control. The examples are intentionally narrower than the original research projects. Public examples were prepared with AI assistance; the private research implementation is not distributed. No real trading performance or live execution is claimed.

## Start here

| Project | What to look at | Evidence |
| --- | --- | --- |
| [03 — Quantitative backtesting](03-quantitative-backtesting/) | Execution lag, three research modes, turnover, costs, OOS evaluation | [Metrics](03-quantitative-backtesting/results/metrics.csv) · [Tests](03-quantitative-backtesting/tests/) |
| [02 — Time-series analysis](02-time-series-analysis/) | Stationarity, ARIMA, chronological selection and diagnostics | [Forecast chart](02-time-series-analysis/results/forecast.png) · [Model selection](02-time-series-analysis/results/model_selection.csv) |
| [05 — Machine learning factor research](05-ml-factor-research/) | Standard IPCA ALS, PCA and nonlinear benchmarks | [Metrics](05-ml-factor-research/results/metrics.csv) · [Methods](05-ml-factor-research/docs/methods.md) |
| [06 — Intelligent quantitative research](06-intelligent-quant-research/) | Toy policy gradient, Markov estimation, CVaR optimization | [Methods](06-intelligent-quant-research/docs/methods.md) · [Policy chart](06-intelligent-quant-research/results/policy.png) |
| [04 — Financial NLP](04-financial-nlp/) | Text classification, sentiment scoring and publication lag | [Predictions](04-financial-nlp/results/predictions.csv) |
| [01 — Financial data engineering](01-financial-data-engineering/) | Point-in-time releases, revisions, frequency aggregation | [PIT snapshot](01-financial-data-engineering/results/pit_snapshot.csv) |

## Research workflow

```mermaid
flowchart LR
    A[Data & availability] --> B[Feature and model research]
    B --> C[Chronological validation]
    C --> D[Risk and portfolio construction]
    D --> E[Out-of-sample evaluation]
    E --> F[Diagnostics and limitations]
```

The diagram describes the research process, not a claim that these six standalone demos form a production trading system.

## Selected evidence

### Execution-aware backtest (synthetic prices)

![Synthetic equity curves](03-quantitative-backtesting/results/wealth.png)

### Time-series forecasting (synthetic AR process)

![Forecast comparison](02-time-series-analysis/results/forecast.png)

The example model does **not** beat the naive benchmark in this run. Negative findings are retained rather than removed.

## Reproduce

Python 3.11/3.12 recommended. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py
python run_all.py --tests
```

Run a single project by changing into its directory and running `python -m examples.demo` and `python -m pytest -q tests`. The default demos need no API key, external dataset, or network access after dependency installation. Optional extensions (ARCH/GARCH, transformer inference, CVXPY) require `requirements-extended.txt` and, for transformers, a compatible local model. See each project's README for scope.

## Research safeguards

- Inputs must be available at the decision time; release dates and observation dates are different.
- Fit preprocessing on training data; choose candidates on validation data; do not tune against test results.
- Purge overlapping forward labels where the demonstration defines a forward trading horizon.
- Distinguish cross-sectional Rank IC from a temporal correlation; distinguish forecasting from tradable returns.
- Report execution timing, turnover, transaction costs, and limitations.
- Use only generated synthetic records in this portfolio. Artificial predictability is intentional in some examples and is not evidence of financial alpha.

See [reproducibility notes](docs/reproducibility.md), [research overview](docs/research-overview.md), [中文導覽](README.zh-TW.md), and [rights and provenance](NOTICE.md).

Local check: **11 tests passed; all six core demos ran successfully.** See [validation report](docs/validation-report.md).
