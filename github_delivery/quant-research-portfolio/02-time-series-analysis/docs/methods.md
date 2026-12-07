# Methods: chronological forecasting

Let y_t be a scalar series observed at t. An ARIMA(p,d,q) model is

$$\phi(B)(1-B)^d y_t=c+\theta(B)\varepsilon_t,$$

where B is the lag operator, p and q are AR and MA orders, and d is the differencing order. The baseline fits candidate orders on training history, scores rolling one-step validation predictions with mean squared error, selects the lowest validation MSE, refits on pre-test observations, then updates the model state with each observed test value without changing its fitted parameters.

The ADF regression tests a unit-root null via

$$\Delta y_t=c+\gamma y_{t-1}+\sum_{j=1}^p\delta_j\Delta y_{t-j}+e_t.$$

KPSS tests a stationarity null; these tests are complementary, not equivalent. The Ljung–Box statistic for residual autocorrelations is Q = n(n+2) sum[rho_k²/(n−k)] over selected lags. In the baseline the reported diagnostic is descriptive and uses the default degrees-of-freedom adjustment (no fitted ARMA order deduction); it is not used as a hard selection criterion. The extended workflow has broader diagnostics.

Compare the one-step RMSE to a last-observation forecast. The model does not automatically win; the included synthetic result is worse than the naive benchmark. No trading inference is drawn from it.