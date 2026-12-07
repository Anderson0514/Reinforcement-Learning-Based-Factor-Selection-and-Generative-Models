# Reproducibility and limitations

The committed results were generated from the public demo code, using fixed seeds. Results may differ slightly across package versions or hardware. All examples are synthetic; in particular the factor backtest and nonlinear target are deliberately constructed with artificial dependence. No performance should be interpreted as evidence of a tradable alpha. The time-series example retains an unfavorable result versus a naive baseline.

The core demos and tests run without ARCH, CVXPY or transformers. The optional extended time-series source, optional local transformer adapter and optional CVXPY wrapper were not runtime-tested in the preparation environment because these dependencies/model weights were unavailable. GitHub Actions is configured but has not yet been run on GitHub. Test results verify selected invariants, not production readiness or complete correctness.

## Data policy

Only synthetic generated samples and outputs are distributed. No TEJ data, full news text, account credentials, model weights or private research parameters are shipped. The financial-data demonstration uses authorized-input adapters; it does not fetch Cnyes or TAIFEX live data. For any real dataset, separately verify permissions, timestamp semantics, corrections, exchange calendar, execution feasibility and survivorship bias.

## License

No open-source license has been selected. See `NOTICE.md` before reuse.
