# Intelligent Quantitative Research — Method Demonstrations

Three independent educational examples represent directions in ongoing research: policy gradients, market-state estimation and constrained portfolio optimization. These examples do not implement or reconstruct the original multi-stage research system.

## What to inspect

- [`src/research.py`](src/research.py): categorical one-step REINFORCE, smoothed first-order Markov transition estimates, standard scenario CVaR LP.
- [`results/policy_probabilities.csv`](results/policy_probabilities.csv): toy action learning.
- [`results/markov_transition.csv`](results/markov_transition.csv): training transition estimate; test log loss is reported separately.
- [`results/cvar_weights.csv`](results/cvar_weights.csv): synthetic long-only allocations.

![Policy learning](results/policy.png)

The runnable CVaR example uses SciPy linear programming. An equivalent standard CVXPY formulation is optional and was not runtime-tested in this environment. The policy-gradient example is a bandit, not a multi-step formula-generation engine; the Markov example uses observed states rather than a dynamic macro-conditioned process. No private action spaces, encoders, rewards, screening, policy-control or portfolio-constraint design are exposed. See [methods](docs/methods.md).

## Quick start

From this project directory with Python 3.11/3.12:

```bash
python -m pip install -r requirements.txt
python -m examples.demo
python -m pytest -q tests
```

See the committed `results/` for synthetic example outputs. Public demos were prepared with AI assistance; review the [portfolio provenance](../NOTICE.md) before reuse.
