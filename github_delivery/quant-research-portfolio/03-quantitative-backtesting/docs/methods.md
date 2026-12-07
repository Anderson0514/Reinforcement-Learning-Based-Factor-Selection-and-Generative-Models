# Methods: backtesting

A score s_it is observable at t. Let P_i(t) denote the specified execution price (open or close). The one-period executable simple return is

$$r_{it}=P_i(t+2)/P_i(t+1)-1.$$

Choose score direction on the validation window only. Purge the last two validation decision dates so no label uses a test-period price. The panel demonstration ranks each cross-section, centers the ranks, then divides by the sum of absolute centered ranks to produce unit gross exposure and approximately zero net exposure. Single-entity positions are signs of the centered score. Single-series research evaluates next-observation score association only.

Given target weights w_t, prior drifted weights v_t, and proportional one-way cost c, turnover is the sum of |w_it−v_it|. Gross return is w_t' r_t, and net return is gross minus c times turnover. Post-return drifted weights are w_i(1+r_i)/(1+net return). Terminal liquidation cost is charged at fold end. Cash is the residual and earns zero. The demo assumes instantaneous fills and no funding/borrow/impact constraints.

Cross-sectional Rank IC is Spearman correlation between contemporaneous scores and future executable returns across entities; a temporal score/return Spearman correlation is reported separately for single entity. Annualized Sharpe is sqrt(A) times average net return divided by sample standard deviation, with zero risk-free return. Annualization A=252 is a synthetic daily convention. Maximum drawdown is the greatest peak-to-trough relative loss.

HAC mean inference uses Bartlett-weighted autocovariances and a normal approximation. Stationary bootstrap uses geometrically distributed block lengths, circular continuation and fixed mean block length 5 in this illustration. Reported 90% percentile intervals and one-sided HAC p-values are descriptive, unadjusted for searching over strategies. Bootstrap assumes approximate stationarity and does not address selection bias; the generic FDR utility is included and tested, but is not applied to these synthetic demo metrics.

Limits: each fold starts flat and ends flat; no live market, margin model, trading calendar beyond synthetic business days, capacity or delisting model. Scores are supplied and their upstream point-in-time construction is assumed; the simulator does not authenticate them.