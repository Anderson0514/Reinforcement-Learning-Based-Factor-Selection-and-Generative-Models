# Reinforcement Learning–Based Factor Selection & Generative Factor Models (292-Factor Research)

This repository is a research-oriented implementation of two complementary directions in quantitative factor modeling:

1. **Factor Selection (from a 292-factor pool)**  
   Select an informative subset of factors to improve out-of-sample performance and stability under realistic constraints.

2. **Factor Generation (generative modeling)**  
   Generate new candidate factors to expand the alpha search space beyond handcrafted operators.

Notebooks included:
- `292因子篩選模型.ipynb`
- `292因子生成模型.ipynb`

---

## Highlights

### Factor Selection (292-factor pool)
- Converts a large factor zoo into a **selection / allocation problem**.
- Designed to control overfitting by emphasizing **out-of-sample evaluation** and stability.
- Typical outputs:
  - Selected factor set (or factor weights)
  - Performance curves (IC/IR, long-short returns, turnover)
  - Stability diagnostics (rolling metrics, regime robustness)

### Factor Generation
- Explores generative approaches that propose **new factor expressions / representations**.
- Typical outputs:
  - Generated factor candidates
  - Filtering / scoring results (IC, correlation to existing factors, redundancy)
  - Ablation comparisons vs baseline factor sets

---

## Research Questions

- How to choose a subset of factors from a large pool (292) that is:
  - predictive (high IC/IR),
  - diversified (low redundancy / multicollinearity),
  - stable (less regime-sensitive),
  - implementable (turnover / capacity / transaction costs)?

- Can generative modeling produce factors that:
  - add incremental alpha beyond existing ones,
  - remain robust out-of-sample,
  - are not merely noisy transformations of existing factors?

---

## Method Overview

### 1) Factor Selection Pipeline (high-level)
A typical selection pipeline can be summarized as:

1. **Input**: factor matrix (time × assets × factors), returns, constraints  
2. **Preprocessing**:
   - winsorization / clipping (optional)
   - cross-sectional standardization (z-score)
   - missing-value handling and alignment
3. **Selection / Optimization**:
   - choose K factors or learn weights
   - include constraints such as:
     - max correlation between chosen factors
     - turnover or stability regularization
     - penalty for redundancy
4. **Evaluation (walk-forward)**:
   - training window → validation → test
   - rolling / expanding backtest
   - report metrics and robustness

### 2) Generative Factor Pipeline (high-level)
1. **Input**: base operators / templates or representation space  
2. **Generate**: candidate factor expressions or embeddings  
3. **Filter**:
   - remove duplicates / near-duplicates
   - enforce sanity checks (NaNs, extreme distributions)
4. **Score**:
   - IC / rank IC / t-stats
   - incremental contribution vs selected/baseline set
5. **Validate**: out-of-sample performance and stability

---

## Metrics Reported (recommended)

You can treat the following as the “minimum set” for a serious quant research repo:

### Predictive / alpha quality
- **IC / Rank IC** (mean, std, t-stat)
- **ICIR** (mean(IC) / std(IC))
- Long-short portfolio performance (annualized return, volatility, Sharpe)

### Risk & implementability
- Max drawdown
- Turnover
- Transaction cost adjusted returns (if modeled)
- Exposure control / neutrality checks (industry/size if applicable)

### Robustness
- Rolling-window stability plots
- Sensitivity to window length / hyperparameters
- Regime split tests (bull/bear / volatility regimes)
- Redundancy diagnostics (factor correlation / VIF / clustering)

---

## Reproducibility

### Recommended environment
- Python 3.10+  
- JupyterLab / Notebook  

Typical packages:
- numpy, pandas, scipy
- scikit-learn
- matplotlib
- torch (if deep RL / deep generative parts are used)

Install:
```bash
pip install -U pip
pip install numpy pandas scipy scikit-learn matplotlib jupyter tqdm
# optional:
# pip install torch
