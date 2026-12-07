# Mathematical and implementation notes

## Notation and timing

Let t be a trading observation, i an asset and j a factor. X[t,i,j] is information observed by close t; r[t+1,i] = C[t+1,i]/C[t,i] − 1 is the next close-to-close return. The generation reward uses cross-sectional ranks of X and r. Rolling operators use trailing observations, never a centered window. The asset universe is defined by labels in the supplied workbook; its historical membership is not independently verified.

## Dual-logit search

At expression depth d, operator logits o_d and data logits a_d parameterize categorical distributions via softmax(logits/temperature). For allowed actions the probability is exp(l_k/T) / Σ_valid exp(l_h/T); prohibited actions have probability exactly zero. An operand is sampled at depth zero and for binary operators thereafter. A trajectory is an ordered list of operator and operand IDs, not a neural embedding. Depth is sampled uniformly from the configured range.

For a factor f, on a date with at least 10 paired observations and nonconstant ranks, IC_t = Corr(rank(f_t), rank(r_{t+1})). R = mean(IC_t) over valid dates, requiring at least 30% valid date coverage and at least two dates. For invalid trajectories the training reward is −1 and the expression is not archived. Using the pre-update exponential baseline b, the gradient update is l ← l + learning_rate × (R−b)(one_hot(action)−p)/temperature. The baseline is then updated by its exponential recursion. Data logits are updated only when an operand was actually sampled. The bounded archive is ranked by training reward; validation scores select the final top K unique trajectories. Holdout scores cannot change the selected formulas.

Splits are chronological: 60% train, 20% validation, remainder test, with one boundary observation removed from each of the first two segments. Formula quality screening uses train observations only. Causal replay uses earlier observations to warm up validation/test rolling windows. The final row has no next observation and is excluded.

## PAC-PPO-style screening

For standardized factor matrix X_t (N assets × P factors), theta ∈ R^P, and concentration scale T, alpha_i = clip(T(exp(clip(X_i theta,−40,40))+1e−6),alpha_min,alpha_max). Sample target weights w ~ Dirichlet(alpha). The log density is log Gamma(sum alpha) − Σ log Gamma(alpha_i) + Σ(alpha_i−1)log w_i. Executed weights are a convex interpolation with the previous allocation. Net active return is w_exec' r_next − mean(r_next) − cost. Transaction costs are brokerage on purchases and sales, plus tax on sales, applied to target-weight changes.

The original approximate PAC direction uses pi_i = alpha_i / sum alpha and an EMA of earlier returns mu_i, then v ∝ Σ_i pi_i(mu_i − pi' mu) X_i. Each step uses a robust median/MAD-centered reward, multiplied by the clipped likelihood ratio and a tail multiplier. This is a normalized heuristic, not the exact derivative of the Dirichlet log density or the canonical PPO clipped surrogate. The original structure is retained so that its incremental value can be tested rather than overstated.

For cumulative episode active return Z, the lower-tail CVaR surrogate is H(eta,Z) = eta − max(eta−Z,0)/q with q the lower-tail probability. The constraint is E[H] ≥ floor. Maximization of reward plus lambda(E[H]−floor), with dual minimization over lambda≥0, motivates lambda ← max(0, lambda − lr_lambda(H−floor)). This fixes the original multiplier sign. The eta update uses a sample subgradient lambda(1−1{Z<eta}/q). The method does not guarantee convergence or feasibility. Episode return risk is horizon-dependent; the floor is not a daily volatility cap.

Dynamic factor importance averages absolute approximate gradient contributions; the second importance score is |theta_j| × std(X_j). Rank points aggregate across seeds. Eligibility and both rankings are based on the first 70% of paired observations. The remaining 30% is exported for portfolio evaluation. No separate validation split is claimed for screening.

## Portfolio optimization

Let w be signed target weights, mu rolling mean returns, f the average of selected factor scores, R the historical return scenarios and q a loss-tail probability. Define loss_t = −R_t w. Empirical CVaR is z + Σ u_t/(q T), subject to u_t≥0 and u_t≥loss_t−z. Maximize mu_weight mu'w + factor_weight f'w − lambda_risk CVaR − cost(w−w_prev), subject to per-asset absolute bounds and gross exposure limit, and optional net/beta equalities. The default is not market-neutral. A cash solution is allowed; there is no risk-free fallback that drops CVaR. The SciPy LP introduces g≥|w| and nonnegative buy/sell variables b,s with w−w_prev=b−s; it preserves the convex piecewise-linear objective. CVXPY remains available when installed.

Rebalance weights stamped d are calculated using observations strictly before d, then applied with a one-observation lag to subsequent close returns. The portfolio holds weights between rebalance dates, charges changes in target weights, and reports arithmetic annualized return and simple cumulative P&L. This conservative timing differs from next-open execution; neither intraday prices nor borrow fees are modeled. Rank importance is unsigned, and the legacy optimizer combines selected factor scores with equal positive signs. Train-only orientation and factor redundancy controls are planned improvements, not implemented results.
