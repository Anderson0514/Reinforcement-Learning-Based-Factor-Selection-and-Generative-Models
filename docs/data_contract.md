# Input and output contract

The input Excel file has five sheets, OPEN/HIGH/LOW/CLOSE/VOLUME. Rows are dates, columns are asset identifiers; the first column is the date index. Identifiers are strings. Dates should be actual spreadsheet dates or parseable ISO strings. The loaders intersect labels, sort dates, normalize vendor suffixes after ` - `, and average duplicate normalized asset columns. Duplicate dates are rejected. Default forward filling and whole-history asset coverage filtering are disabled. No clipping of realized returns is applied by the CLI. Missing returns are kept missing for generation and explicitly set to zero in the screening/backtest experiment; users must address suspension/delisting economics in real data. Provide adjusted prices and a consistent historical universe. Do not distribute licensed data.

## Generation

`metadata.json`: configuration, input pool and ordered expression metadata (train, validation and holdout rank IC; null if unavailable). `candidate_scores.csv`: selected candidates in validation rank order. `generated_factors_long.csv.gz`: date, asset, value, factor. `top1_factor.csv`: date-by-asset panel for the highest validation-ranked expression. The full-history export includes test-period values for analysis; never use those values to select a candidate. `run_config.json`: CLI arguments and input SHA-256.

## Screening

`factor_catalog_diagnostics.csv`: each registered ID's placeholder/error/coverage status. `alpha_001_292_features_cache.npz`: X_used (time × asset × factor), r_next (time × asset), dates_X, dates_r, assets, factor_names and coverage metadata. `heldout_test_data_pacppo.npz`: heldout X, returns, benchmark and dates. `pacppo_checkpoint_seed*.json`: final policy parameters for inspection; not a full resumable training state. `final_rank_dynamicPAC.csv`, `final_rank_coqueret.csv`, `points_matrix_*.csv`: aggregated rankings and per-seed rank points. `training_logs_all_seeds.csv` and per-seed logs/importance files retain training diagnostics. The CLI rebuilds features for the first seed and shares the same cache across seeds in that run. Only load locally generated, trusted NPZ files; object arrays use pickle support.

## Backtest

`weights.csv`: rebalance-date target positions. `returns.csv`: date, net and gross returns, benchmark, simple NAV and compounded diagnostic NAV. `metrics.csv`: annualized arithmetic return, volatility, Sharpe, drawdown, Calmar, beta and alpha, cumulative arithmetic return. `equity.png`: arithmetic cumulative return curve. The default costs are 14.25 bps brokerage per side and 30 bps sale tax, with zero slippage; these are research assumptions, not a quote of current applicable rates.
