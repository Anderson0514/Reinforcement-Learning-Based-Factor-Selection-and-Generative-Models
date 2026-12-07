# Reinforcement Learning for Quantitative Factor Research

**Anderson0514 · Quantitative research portfolio**

A research implementation of two complementary approaches to systematic equity factor modeling: **dual-logit symbolic factor generation** and **PAC-PPO-style factor screening with CVaR-aware portfolio construction**. The project explores whether a learned search policy can help navigate a large, structured factor space while keeping evaluation chronological and transaction costs explicit.

> Research prototype, not a production trading system. The included results are from synthetic OHLCV data, not observed market returns. No claim of superior investment performance is made.

## Research architecture

```mermaid
flowchart TD
    A[OHLCV panels] --> B[Alignment and causal operators]
    B --> C[292-slot alpha catalog]
    B --> D[Dual-logit expression policy]
    C --> D
    C --> E[Dirichlet policy / PAC-PPO-style screening]
    D --> F[Train reward → validation ranking → holdout IC]
    E --> G[Multi-seed factor ranking]
    G --> H[CVaR and cost-aware portfolio optimizer]
    H --> I[Chronological holdout backtest]
```

| Research component | Implementation |
|---|---|
| Symbolic factor generation | Two categorical policies select operators and operands; 74 parameterized operator actions; REINFORCE with an exponential moving baseline |
| Factor screening | Dirichlet allocation policy, PAC-style approximate update, clipped likelihood ratio, lower-tail return constraint and multi-seed rank aggregation |
| Portfolio construction | Long/short weights, gross exposure and per-asset limits, optional net/beta constraints, CVaR penalty and asymmetric trading costs |
| Evaluation | Chronological splits, training-only factor eligibility, fixed validation selection, holdout ranking/returns and diagnostic files |
| Reproducibility | CLI, explicit input path, run manifests, synthetic data generator, regression tests and CI workflow |

The original catalog contains **292 registered IDs**, of which **162 are explicit unimplemented placeholders**; the remaining 130 are implemented formula slots, including formulas dependent on inputs that may not be available. These IDs are preserved for compatibility. The catalog is not a claim to have implemented all 292 published formulas or independently verified their fidelity to source publications.

## Quick start

Python 3.10–3.12 is recommended. Run these commands in the repository root. No proprietary dataset is required for the demonstration.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/make_synthetic_data.py --out data/synthetic.xlsx --days 280 --assets 16
python -m factor_research generate --data data/synthetic.xlsx --out runs/generation --episodes 30 --max-depth 3 --top-k 3
python -m factor_research screen --data data/synthetic.xlsx --out runs/screening --episodes 2 --seeds 0 1
python -m factor_research backtest --screen-dir runs/screening --out runs/backtest --lookback 20 --top-k 5
python -m pytest -q
```

The demonstration uses deliberately small training budgets and is intended to verify the research pipeline, not to optimize performance. Each CLI run requires an empty output directory to prevent accidental reuse of stale outputs. The generator may take several minutes depending on the number and depth of rolling operators. CVXPY is the default portfolio backend when installed; SciPy HiGHS is used otherwise for the same linear objective and constraints. Only the SciPy backend was executed in the supplied smoke test.

### Real-data input

Supply your own Excel workbook using `--data`. It must contain `OPEN`, `HIGH`, `LOW`, `CLOSE`, and `VOLUME` sheets, each with dates in the first column and one asset per remaining column. Dates and asset labels must align across sheets. The generation loader also supports common Chinese sheet names; the screening CLI uses the five English names above. Data should be point-in-time, consistently adjusted for corporate actions and include the intended historical investable universe. A true VWAP or turnover series is not required: the supplied loaders use typical price and close-times-volume proxies respectively. No licensed market data is distributed.

For larger experiments, increase `--episodes`, use more seeds and freeze all configuration choices before inspecting test results. The 70/30 screening split and 60/20/20 generation split are fixed in this release; the backtest uses the initial holdout observations as its rolling warm-up. Do not tune on the supplied holdout.

## Methods

### 1. Dual-logit factor generation

An expression is a sequence of operator/data choices. At depth zero a unary operator consumes a base panel; later binary actions consume another panel. Legal-action masking excludes binary actions at the first step. The policy maximizes mean cross-sectional Spearman rank IC against the next trading observation's close-to-close return. Only training-period IC updates the policy. A bounded archive of unique trajectories is scored on validation, and selected formulas are replayed on full causal history for a final test score. Boundary labels are purged and sparsely supported scores are excluded.

### 2. PAC-PPO-style factor screening

A linear factor score parameterizes the concentration of a Dirichlet distribution over asset weights. Sampled allocations are evaluated against an equal-weight benchmark after trading costs. The original normalized PAC-style update uses a clipped likelihood ratio and tail-dependent weighting; a projected dual multiplier responds to violations of a lower-tail return constraint. Dynamic contribution scores and `abs(theta) × std(X)` scores are converted to rank points and aggregated across independent seeds.

This is an experimental approximate update, **not a canonical PPO implementation, a proven policy-gradient estimator, or a guarantee of satisfying the CVaR floor**. See [methodology](docs/methodology.md) for details and limitations.

### 3. Portfolio construction

Selected factor panels are combined with rolling historical mean returns in a constrained long/short allocation. The objective penalizes estimated loss CVaR and changes in position weights. Optimization retains the requested risk term even when cash is optimal; solver failures are explicit. The separate portfolio experiment retains the original equal-sign factor combination and does not directly deploy the learned Dirichlet weights. This distinction matters when interpreting results.

## Reproducible synthetic smoke test

The following outputs were generated using 280 fictional business-day observations, 16 fictional assets, a fixed data seed of 2026, 30 generation episodes, and two screening seeds with two episodes each.

| Diagnostic | Observed result |
|---|---:|
| Registered catalog IDs | 292 |
| Unimplemented placeholders | 162 |
| Factors retained by training eligibility (screening) | 120 |
| Factors failing training coverage or variation | 10 |
| Candidate formulas exported | 3 |
| Automated tests | 11 passed, 1 skipped |

The highest validation-ranked generated expression had validation IC about **0.0545**, but test IC approximately **0.0000**. The synthetic portfolio's arithmetic cumulative net return was **−4.97%**. Both are intentionally reported without selecting favorable outcomes. Independent synthetic returns are not evidence of alpha. These results do not establish that RL beats random search, rank-IC screening or alternative optimization methods.

![Synthetic portfolio cumulative return, not market performance](results/synthetic/equity.png)

*Fictional prices and returns only; the strategy includes transaction costs and a holdout warm-up. The plot uses arithmetic cumulative return rather than compounded wealth.*

Detailed output: [candidate IC scores](results/synthetic/candidate_scores.csv) · [catalog diagnostics](results/synthetic/factor_catalog_diagnostics.csv) · [portfolio metrics](results/synthetic/portfolio_metrics.csv) · [run details](results/synthetic/README.md).

## Repository structure

```text
factor_research/
  generation.py     # Full original operator family + revised dual-logit pipeline
  screening.py      # Full alpha catalog + PAC-PPO-style training / ranking
  portfolio.py      # CVXPY and equivalent SciPy LP portfolio optimizer / backtest
  __main__.py       # CLI and run manifests
notebooks/          # Guided Jupyter entry points importing the same full modules
examples/           # Reproducible synthetic data generator
results/synthetic/  # Executed demonstration outputs
tests/              # Automated regression tests
docs/               # Methodology, input/outputs, changes and limitations
```

Read [data and output contract](docs/data_contract.md) for exact formats and [revision notes](docs/revision_notes.md) for changes from the original notebooks.

## Limitations and next experiments

- Real-market data, publication lags, historical universe membership, delistings, borrow costs, lot constraints, execution prices and capacity must be validated separately. Missing screening returns currently use an explicit zero convention; this is not appropriate for every production use case.
- The factor catalog has not been independently verified against the original alpha publications. Some inputs (benchmark, industry classifications and style factors) are unavailable through the default OHLCV loader.
- Single chronological holdouts do not establish robustness. Walk-forward evaluation, block-bootstrap uncertainty, equal-budget random-search comparisons, ablation and factor direction/redundancy controls are future experiments, not completed features.
- The full CVXPY backend still requires independent runtime validation; the bundled smoke test used HiGHS. Simple-return accounting and target-weight turnover are approximations, not an execution simulator.

## Author

**Anderson0514** · Graduate research in finance, quantitative trading, machine learning and time-series analysis.
