"""Selected generic routines from the existing research backtest source."""
from __future__ import annotations
import math
import numpy as np
from scipy import stats

class EvaluationError(ValueError):
    pass

def hac_mean(values: np.ndarray, holding: int, lag_override: int | None = None) -> dict[str, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"mean": np.nan, "standard_error": np.nan, "t_stat": np.nan, "p_one_sided": np.nan, "lags": np.nan}
    # Andrews/Newey-West 常用 n^(2/9) 初始帶寬；重疊持有至少 h-1 階。
    lag = min(n - 1, max(holding - 1, int(math.floor(4 * (n / 100) ** (2 / 9))))) if lag_override is None else min(n - 1, lag_override)
    if lag < holding - 1 and n > holding:
        raise EvaluationError("HAC lags 小於持有期重疊引起的最低落後期")
    z = x - x.mean()
    v = float(z @ z / n)
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * float(z[k:] @ z[:-k] / n)
    se = math.sqrt(max(0.0, v) / n)
    t = float(x.mean() / se) if se > 1e-15 else np.nan
    return {"mean": float(x.mean()), "standard_error": se, "t_stat": t,
            "p_one_sided": float(stats.norm.sf(t)) if np.isfinite(t) else np.nan, "lags": lag}

def stationary_indices(n: int, length: int, rng: np.random.Generator) -> np.ndarray:
    out = np.empty(n, dtype=np.int64)
    out[0] = int(rng.integers(n))
    restart = rng.random(n - 1) < 1 / max(length, 1)
    choices = rng.integers(n, size=n - 1)
    for i in range(1, n):
        out[i] = choices[i - 1] if restart[i - 1] else (out[i - 1] + 1) % n
    return out

def drawdown(returns: np.ndarray) -> tuple[np.ndarray, float, int, float]:
    x = np.asarray(returns, dtype=float)
    if not len(x):
        return np.array([]), np.nan, 0, np.nan
    wealth = np.concatenate(([1.0], np.cumprod(1 + x)))
    if np.min(wealth) <= 0:
        return np.full(len(x), np.nan), np.nan, 0, np.nan
    peak = np.maximum.accumulate(wealth)
    dd = wealth / peak - 1
    underwater = dd[1:]
    duration = longest = 0
    for v in underwater:
        duration = duration + 1 if v < -1e-12 else 0
        longest = max(longest, duration)
    return underwater, float(-min(dd)), longest, float(np.sqrt(np.mean(underwater ** 2)))

def fdr_adjust(p: np.ndarray, method: str) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return out
    order = valid[np.argsort(p[valid])]
    m = len(order)
    pv = p[order]
    if method == "Holm":
        q = np.maximum.accumulate((m - np.arange(m)) * pv)
    else:
        constant = np.sum(1 / np.arange(1, m + 1)) if method == "BY" else 1.0
        q = np.minimum.accumulate((constant * m * pv / np.arange(1, m + 1))[::-1])[::-1]
    out[order] = np.clip(q, 0, 1)
    return out
