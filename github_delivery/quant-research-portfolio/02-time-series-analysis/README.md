# Time-Series Analysis Framework

A chronological forecasting demonstration alongside a broader generic time-series workflow from the existing research source. The small baseline is fully runnable; the extended source has not been runtime-tested here because `arch` is unavailable.

## What to inspect

- [`src/baseline.py`](src/baseline.py): training-only fitting, ARIMA candidate validation, rolling one-step forecasts, ADF/KPSS and Ljung–Box diagnostics.
- [`src/time_series_workflow.py`](src/time_series_workflow.py): existing generic three-mode workflow with broader stationarity/risk models, including ARCH/GARCH and restricted IGARCH estimation; read its module docstring for exact limitations.
- [`results/metrics.csv`](results/metrics.csv): synthetic test RMSE **0.8844** vs naive **0.8093**. The baseline did not outperform the naive model.
- [`results/model_selection.csv`](results/model_selection.csv): selected order and diagnostics by fold.

![Forecast](results/forecast.png)

## Optional extended workflow

From this directory, after installing root `requirements-extended.txt`:

```bash
python src/time_series_workflow.py --init-config config.local.json
python src/time_series_workflow.py --demo --mode single_series
# Edit config.local.json to point to your authorized data before running:
python src/time_series_workflow.py --config config.local.json
```

The extended demo creates its own output folder; review outputs and input contract separately. Not all specialized models or hypothesis tests are implemented. See [methods](docs/methods.md).

## Quick start

From this project directory with Python 3.11/3.12:

```bash
python -m pip install -r requirements.txt
python -m examples.demo
python -m pytest -q tests
```

See the committed `results/` for synthetic example outputs. Public demos were prepared with AI assistance; review the [portfolio provenance](../NOTICE.md) before reuse.
