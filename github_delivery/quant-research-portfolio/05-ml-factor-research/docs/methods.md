# Methods: PCA, standard IPCA and nonlinear benchmarks

Let z_it be an L-dimensional characteristic vector, Γ an L×K loading matrix and f_t a K-dimensional latent factor. Standard IPCA specifies

$$r_{it}=z_{it}^{\top}\Gamma f_t+\epsilon_{it}.$$

For fixed Γ, write A_t=Z_tΓ and solve ridge least squares

$$f_t=(A_t^{\top}A_t+\lambda I)^{-1} A_t^{\top}r_t.$$

For fixed f_t, stack rows with entries z_it,l f_t,k (row-major ordering of Γ); solve a second ridge least squares problem for vec(Γ). Apply a QR normalization Γ_raw=QR and transform factors to R f_t so fitted values remain unchanged. Iterate using training reconstruction MSE convergence; regularization and normalization are simple illustrative choices, not a globally optimal estimator or a proof of identification. The demonstration fixes K=2 and balanced complete data. Latent factors here use contemporaneous r_t and cannot be treated as known future-return predictors.

PCA separately standardizes training features, estimates principal directions on training only, and projects test characteristics using the frozen transformation.

The independent nonlinear example splits by decision time before flattening the panel. It purges one decision at each selection boundary for a one-period label, fits Ridge and XGBoost candidates on training, selects on validation MSE and freezes the model before test prediction. No private feature selection, SHAP method, NTA or regime scanner is implemented. Synthetic nonlinear dependence is built into the target; this is a functional test, not market evidence.