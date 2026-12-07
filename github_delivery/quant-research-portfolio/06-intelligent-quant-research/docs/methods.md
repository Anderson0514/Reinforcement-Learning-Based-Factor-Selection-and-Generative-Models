# Methods: standard policy gradients, Markov chains and CVaR

## REINFORCE toy bandit

For logits θ and categorical probabilities π_θ(a)=exp(θ_a)/Σ_b exp(θ_b), the one-step objective is expected reward J=E[R]. The score-function identity yields the stochastic update

$$\theta \leftarrow \theta+\eta(R-b)\nabla_\theta\log\pi_\theta(a).$$

The baseline b is an exponential moving average of earlier rewards. The score gradient is e_a−π. The toy reward is synthetic; no factor expressions, multi-step state encoder, policy constraints or GAE are used.

## First-order Markov chain

For observed discrete states S_t, count transitions n_ij in training. With symmetric pseudocount α>0,

$$\widehat P_{ij}=\frac{n_{ij}+\alpha}{\sum_j n_{ij}+K\alpha}.$$

Evaluate frozen probabilities on test transitions by mean negative log probability. The example has observed states and fixed transitions, not a latent-state or macro-conditioned dynamic model.

## Scenario CVaR

Given m training scenario returns r_s, weights w and confidence β, minimize the empirical Rockafellar–Uryasev CVaR objective

$$\min_{w,\xi,u}\quad \xi+\frac{1}{m(1-\beta)}\sum_{s=1}^m u_s$$

subject to u_s≥−r_s'w−ξ, u_s≥0, w≥0 and Σw_i=1. ξ is free. This is a linear program with no private objective or constraint terms. The default solver is SciPy HiGHS; an equivalent optional CVXPY wrapper is supplied. Report test loss for frozen training weights. No actual capital, transaction costs, short allocation or risk-budget policy is represented.