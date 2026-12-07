# Machine Learning Factor Research

Standard public baselines for latent characteristics-based factors, dimension reduction and nonlinear prediction. The private feature selection and risk-direction screening rules are not included.

## What to inspect

- [`src/models.py`](src/models.py): training-only PCA, balanced-panel standard IPCA alternating least squares, Ridge/XGBoost comparison.
- [`results/ipca_train_convergence.csv`](results/ipca_train_convergence.csv): in-sample reconstruction convergence, not predictive performance.
- [`results/validation_models.csv`](results/validation_models.csv): time-split model selection.
- [`results/metrics.csv`](results/metrics.csv): selected nonlinear benchmark vs Ridge on a synthetic target.

![IPCA convergence](results/ipca_convergence.png)

In this synthetic run the validation-selected XGBoost depth-3 model has test MSE about 0.7444 vs Ridge 1.0519. The target includes an interaction and threshold by construction. This does not establish performance on market data. The IPCA result is a contemporaneous latent factor reconstruction, not a future-return forecast. No private K selection, NTA, SHAP candidate scanner, custom interaction-selection algorithm or thesis innovations are distributed. See [methods](docs/methods.md).

## Quick start

From this project directory with Python 3.11/3.12:

```bash
python -m pip install -r requirements.txt
python -m examples.demo
python -m pytest -q tests
```

See the committed `results/` for synthetic example outputs. Public demos were prepared with AI assistance; review the [portfolio provenance](../NOTICE.md) before reuse.
