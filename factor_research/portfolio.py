import os
import numpy as np
import pandas as pd
try:
    import cvxpy as cp
except ImportError:
    cp = None
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# =========================================================
# ✅ 7.1) 成本：回測/解權重「強制共用」同一套 COST_CFG
# =========================================================
if "COST_CFG" not in globals() or not isinstance(globals().get("COST_CFG", None), dict):
    COST_CFG = dict(
        brokerage_bps=14.25,   # 手續費（買賣都收）
        sell_tax_bps=30.0,     # 交易稅（賣出收）
        slippage_bps=0.0,      # 滑價（bps）
    )
    print("[WARN] 找不到訓練段 COST_CFG，改用預設 COST_CFG =", COST_CFG)
else:
    COST_CFG = globals()["COST_CFG"]
    print("[INFO] 沿用訓練段 COST_CFG =", COST_CFG)

def _resolve_cost_bps(cost_cfg: dict) -> tuple[float, float, float]:
    """
    回傳 (brokerage_bps, sell_tax_bps, slippage_bps)
    支援兩種格式：
      1) brokerage_bps / sell_tax_bps / slippage_bps
      2) commission_rate / sell_tax_rate / slippage_bps   (rate 是小數)
    """
    # brokerage
    if "brokerage_bps" in cost_cfg:
        brokerage_bps = float(cost_cfg["brokerage_bps"])
    elif "commission_rate" in cost_cfg:
        brokerage_bps = float(cost_cfg["commission_rate"]) * 10000.0
    else:
        raise KeyError("COST_CFG 缺少 brokerage_bps 或 commission_rate")

    # sell tax
    if "sell_tax_bps" in cost_cfg:
        sell_tax_bps = float(cost_cfg["sell_tax_bps"])
    elif "sell_tax_rate" in cost_cfg:
        sell_tax_bps = float(cost_cfg["sell_tax_rate"]) * 10000.0
    else:
        raise KeyError("COST_CFG 缺少 sell_tax_bps 或 sell_tax_rate")

    slippage_bps = float(cost_cfg.get("slippage_bps", 0.0))
    return brokerage_bps, sell_tax_bps, slippage_bps

BROKERAGE_BPS, SELL_TAX_BPS, SLIPPAGE_BPS = _resolve_cost_bps(COST_CFG)
print(f"[INFO] cost(bps) -> brokerage={BROKERAGE_BPS:.4f}, sell_tax={SELL_TAX_BPS:.4f}, slippage={SLIPPAGE_BPS:.4f}")

# =========================================================
# ✅ 7.2) CONFIG：你只需要改這區（回測用）
# =========================================================
TEST_NPZ  = "heldout_test_data_pacppo.npz"
CACHE_NPZ = "alpha_001_292_features_cache.npz"

# 用哪個最終排名檔做 Top-K
RANK_MODE = "coqueret"   # "coqueret" or "dynamic"
RANK_CSV  = "final_rank_coqueret.csv" if RANK_MODE.lower().startswith("coq") else "final_rank_dynamicPAC.csv"

TOP_K = 10
LOOKBACK_DAYS = 60

# "D"=日, "W"=週, "M"=月, "Q"=季
REBAL_FREQ = "W"
REBAL_EVERY_N_DAYS_IF_D = 1

CLIP_RETURNS = False
CLIP_RANGE = (-0.15, 0.15)

WEIGHT_OUT = f"ls_weights_{REBAL_FREQ}_top{TOP_K}_{RANK_MODE}.csv"

# =========================================================
# 風險/約束（沿用你原本）
# =========================================================
eps = 1e-12

USE_CVAR_PENALTY = True
CVAR_PENALTY_W   = 1.0
CVAR_ALPHA       = 0.05

LS_BOUND   = 0.20
MAX_GROSS  = 1.00
MARKET_NEUTRAL = False

USE_BETA_CONSTRAINT = False
TARGET_BETA         = 1.0

RET_OBJ_WEIGHT = 1.0
FAC_OBJ_WEIGHT = 0.5

TRADING_DAYS = 252
RISK_FREE_ANNUAL = 0.01


# =========================================================
# 8) 小工具
# =========================================================
def _normalize_code(s: str) -> str:
    if s is None:
        return ""
    s = str(s).strip()
    return s

def _normalize_factor_name(name: str) -> str:
    if name is None:
        return ""
    s = str(name).strip()
    if s.lower().startswith("alpha"):
        digits = "".join(ch for ch in s if ch.isdigit())
        if digits:
            return f"alpha_{int(digits):03d}"
    return s

def _ensure_time_by_asset(df: pd.DataFrame) -> pd.DataFrame:
    def _looks_like_dates(vals) -> bool:
        vals = list(vals)
        if len(vals) == 0:
            return False
        fmts = ["%Y-%m-%d", "%Y/%m/%d", "%Y%m%d", "%Y-%m", "%Y/%m"]
        ok = 0
        for v in vals:
            if v is None:
                continue
            s = str(v).strip()
            parsed = False
            for f in fmts:
                try:
                    pd.to_datetime(s, format=f)
                    parsed = True
                    break
                except Exception:
                    pass
            if not parsed:
                try:
                    pd.to_datetime(s)
                    parsed = True
                except Exception:
                    parsed = False
            if parsed:
                ok += 1
        return ok >= 0.7 * len(vals)

    idx_is_date = _looks_like_dates(df.index)
    col_is_date = _looks_like_dates(df.columns)

    if idx_is_date and not col_is_date:
        out = df.copy()
        out.index = pd.to_datetime(out.index, errors="coerce")
        return out.sort_index()

    if col_is_date:
        out = df.T.copy()
        out.index = pd.to_datetime(out.index, errors="coerce")
        return out.sort_index()

    out = df.copy()
    out.index = pd.to_datetime(out.index, errors="coerce")
    return out.sort_index()

def _dedup_columns_by_mean(df: pd.DataFrame) -> pd.DataFrame:
    if df.columns.duplicated().any():
        dup = df.columns[df.columns.duplicated()].unique().tolist()
        print(f"[WARN] duplicated asset columns detected (show up to 30): {dup[:30]}")
        df = df.T.groupby(level=0).mean().T
    return df

def _cs_zscore(df: pd.DataFrame) -> pd.DataFrame:
    def z(row: pd.Series):
        v = row.replace([np.inf, -np.inf], np.nan).dropna()
        if v.size < 2:
            return row * 0.0
        m = v.mean()
        s = v.std(ddof=0)
        if (s == 0) or np.isnan(s):
            return row * 0.0
        return ((row - m) / s).fillna(0.0)
    return df.apply(z, axis=1)

def _pick_solver_order():
    solvers = []
    if hasattr(cp, "CLARABEL"):
        solvers.append(cp.CLARABEL)
    if hasattr(cp, "ECOS"):
        solvers.append(cp.ECOS)
    solvers.append(cp.SCS)
    return solvers


# =========================================================
# 9) 讀測試期 rets_test（並去重）
# =========================================================
def load_test_returns_from_npz(npz_path: str) -> pd.DataFrame:
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"找不到 {npz_path}")

    data = np.load(npz_path, allow_pickle=True)
    r_test     = data["r_test"]
    dates_test = data["dates_test"]
    assets     = data["assets"]

    cols = [_normalize_code(a) for a in assets]
    idx  = pd.to_datetime(dates_test)

    df = pd.DataFrame(r_test, index=idx, columns=cols)
    df = df.sort_index()
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    df = _dedup_columns_by_mean(df)
    return df


# =========================================================
# 10) 讀排名 CSV → Top K 因子
# =========================================================
def load_top_factors_from_rank_csv(rank_csv_path: str, k: int = 3) -> list[str]:
    if not os.path.exists(rank_csv_path):
        raise FileNotFoundError(f"找不到 {rank_csv_path}")

    df = pd.read_csv(rank_csv_path, index_col=0)

    if "total_points" in df.columns:
        df = df.sort_values(["total_points", "appear_cnt"], ascending=False)

    factors = df.index.astype(str).tolist()
    factors = [_normalize_factor_name(x) for x in factors]
    return factors[:int(k)]


# =========================================================
# 11) 從 cache NPZ 讀取因子面板（X_used / factor_names / dates_X / assets）
# =========================================================
def load_factor_panels_from_cache_npz(
    cache_npz_path: str,
    wanted_factors: list[str],
    rets_index: pd.DatetimeIndex,
    rets_cols: list[str],
    do_cs_zscore: bool = True,
) -> dict[str, pd.DataFrame]:

    if not os.path.exists(cache_npz_path):
        raise FileNotFoundError(f"找不到 cache：{cache_npz_path}")

    z = np.load(cache_npz_path, allow_pickle=True)
    keys = list(z.files)

    need = ["X_used", "factor_names", "dates_X", "assets"]
    if not all(k in z.files for k in need):
        raise ValueError(f"[CACHE ERROR] cache keys 不符合預期。npz keys={keys}")

    X_used = z["X_used"]
    factor_names = [str(x) for x in z["factor_names"].tolist()]
    factor_names = [_normalize_factor_name(nm) for nm in factor_names]

    dates_X = pd.to_datetime(z["dates_X"])
    assets  = [_normalize_code(a) for a in z["assets"].tolist()]

    if X_used.ndim != 3:
        raise ValueError(f"[CACHE ERROR] X_used 不是 3D，shape={X_used.shape}，npz keys={keys}")

    a0, a1, a2 = X_used.shape

    # 轉成 (T, N, F)
    if (a0 == len(dates_X)) and (a1 == len(assets)) and (a2 == len(factor_names)):
        arr_tnf = X_used
    elif (a0 == len(dates_X)) and (a1 == len(factor_names)) and (a2 == len(assets)):
        arr_tnf = np.transpose(X_used, (0, 2, 1))
    elif (a0 == len(factor_names)) and (a1 == len(dates_X)) and (a2 == len(assets)):
        arr_tnf = np.transpose(X_used, (1, 2, 0))
    else:
        raise ValueError(
            "[CACHE ERROR] 無法辨識 X_used 維度排列。\n"
            f"- X_used.shape={X_used.shape}\n"
            f"- len(dates_X)={len(dates_X)}, len(assets)={len(assets)}, len(factor_names)={len(factor_names)}\n"
            f"- npz keys={keys}"
        )

    name_to_j = {nm: j for j, nm in enumerate(factor_names)}

    wanted_factors = [_normalize_factor_name(x) for x in wanted_factors]
    missing = [f for f in wanted_factors if f not in name_to_j]
    if missing:
        raise ValueError(
            f"[CACHE ERROR] cache factor_names 裡找不到 wanted factors：{missing}\n"
            f"（提示：檢查 ranking CSV 的 index 是否真的是 alpha_001~alpha_292）"
        )

    def _finalize(df: pd.DataFrame) -> pd.DataFrame:
        df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        df = df.sort_index()
        df = _dedup_columns_by_mean(df)

        # 對齊 rets_test 的日期/股票集合
        df = df.reindex(index=rets_index, method="ffill").fillna(0.0)
        df = df.reindex(columns=rets_cols).fillna(0.0)

        if do_cs_zscore:
            df = _cs_zscore(df)
        return df

    out = {}
    for f in wanted_factors:
        j = name_to_j[f]
        mat = arr_tnf[:, :, j]  # (T,N)
        df = pd.DataFrame(mat, index=dates_X, columns=assets)
        out[f] = _finalize(df)

    return out


# =========================================================
# 12) beta（可選）
# =========================================================
def estimate_stock_beta(returns: pd.DataFrame, window: int = 60) -> pd.Series:
    if len(returns) < 2:
        return pd.Series(0.0, index=returns.columns)
    use = returns.tail(window)
    mkt = use.mean(axis=1)
    var_mkt = mkt.var(ddof=0)
    if var_mkt <= 1e-12:
        return pd.Series(0.0, index=returns.columns)
    out = {}
    for c in use.columns:
        cov = np.cov(use[c].values, mkt.values)[0, 1]
        out[c] = cov / var_mkt if var_mkt > 0 else 0.0
    return pd.Series(out)


# =========================================================
# 13) ✅ 解單期權重（含台股成本 + CVaR）
# =========================================================
def _solve_scipy_lp(R, score, alpha, ls_bound, max_gross, use_cvar, penalty,
                    neutral, beta, beta_target, w_prev, brokerage_bps, sell_tax_bps, slippage_bps):
    """HiGHS formulation of the same linear CVaR + turnover objective.

    Variables: weights, absolute exposure, buy and sell changes, VaR, excess loss.
    """
    from scipy.optimize import linprog
    T,N=R.shape
    use_tail=bool(use_cvar and penalty>0)
    z=4*N; u=z+1; size=u+T if use_tail else z
    c=np.zeros(size); c[:N]=-score
    prev=np.zeros(N) if w_prev is None else np.asarray(w_prev)
    if w_prev is not None:
        c[2*N:3*N]=(brokerage_bps+slippage_bps)*1e-4
        c[3*N:4*N]=(brokerage_bps+slippage_bps+sell_tax_bps)*1e-4
    if use_tail:
        c[z]=penalty; c[u:]=penalty/(alpha*T)
    A=[]; B=[]; E=[]; F=[]
    for i in range(N):
        for sign in (-1,1):
            row=np.zeros(size); row[i]=sign; row[N+i]=-1; A.append(row); B.append(0.)
        row=np.zeros(size); row[i]=1; row[2*N+i]=-1; row[3*N+i]=1; E.append(row); F.append(prev[i])
    row=np.zeros(size); row[N:2*N]=1; A.append(row); B.append(max_gross)
    if use_tail:
        for t in range(T):
            row=np.zeros(size); row[:N]=-R[t]; row[z]=-1; row[u+t]=-1; A.append(row); B.append(0.)
    if neutral:
        row=np.zeros(size); row[:N]=1; E.append(row); F.append(0.)
    if beta is not None:
        row=np.zeros(size); row[:N]=beta; E.append(row); F.append(beta_target)
    bounds=[(-ls_bound,ls_bound)]*N+[(0,None)]*(3*N)
    if use_tail: bounds += [(None,None)]+[(0,None)]*T
    fit=linprog(c,A_ub=np.asarray(A),b_ub=np.asarray(B),A_eq=np.asarray(E),b_eq=np.asarray(F),bounds=bounds,method='highs')
    if not fit.success:
        raise RuntimeError(f"Portfolio LP failed: {fit.message}")
    return fit.x[:N]


def solve_cvx_one_step(
    past_rets: pd.DataFrame,
    past_factors: dict[str, pd.DataFrame],
    factor_names: list[str],
    alpha: float = 0.05,
    ls_bound: float = 0.2,
    max_gross: float = 1.0,
    use_cvar_penalty: bool = True,
    cvar_penalty_w: float = 1.0,
    use_beta: bool = False,
    beta_target: float = 1.0,
    market_neutral: bool = False,
    ret_obj_weight: float = 1.0,
    fac_obj_weight: float = 0.5,
    w_prev: np.ndarray | None = None,
    brokerage_bps: float = 14.25,
    sell_tax_bps: float = 30.0,
    slippage_bps: float = 0.0,
) -> pd.Series:

    if not 0 < alpha <= 1:
        raise ValueError("Invalid CVaR tail probability")
    T, N = past_rets.shape
    if N == 0 or T < 10:
        return pd.Series(0.0, index=past_rets.columns)

    mu = past_rets.mean(axis=0).values

    scores = []
    for f in factor_names:
        fac_df = past_factors[f].reindex(index=past_rets.index, columns=past_rets.columns).fillna(0.0)
        scores.append(fac_df.iloc[-1].values)
    scores = np.vstack(scores) if len(scores) > 0 else np.zeros((0, N))
    fac_score = scores.mean(axis=0) if scores.size > 0 else np.zeros(N)

    R = past_rets.values
    if cp is None:
        beta = estimate_stock_beta(past_rets).reindex(past_rets.columns).fillna(0.).values if use_beta else None
        solution = _solve_scipy_lp(R, ret_obj_weight*mu+fac_obj_weight*fac_score, alpha, ls_bound, max_gross,
            use_cvar_penalty, cvar_penalty_w, market_neutral, beta, beta_target, w_prev,
            brokerage_bps, sell_tax_bps, slippage_bps)
        return pd.Series(solution,index=past_rets.columns)
    w = cp.Variable(N)

    # CVaR
    r_p = R @ w
    loss = -r_p
    z = cp.Variable(1)
    u = cp.Variable(T)
    constr = []
    for t in range(T):
        constr += [u[t] >= loss[t] - z, u[t] >= 0]
    cvar_expr = z + (1.0 / (alpha * T)) * cp.sum(u)

    # constraints
    constr += [w >= -ls_bound, w <= ls_bound]
    constr += [cp.norm1(w) <= max_gross]
    if market_neutral:
        constr += [cp.sum(w) == 0]
    if use_beta:
        beta_vec = estimate_stock_beta(past_rets).reindex(past_rets.columns).fillna(0.0).values
        constr += [beta_vec @ w == beta_target]

    # objective
    obj = ret_obj_weight * (mu @ w) + fac_obj_weight * (fac_score @ w)

    # ✅ in-solver turnover cost penalty： (手續費+滑價)*買賣 + 交易稅*賣出
    if w_prev is not None:
        delta = w - w_prev
        buy  = cp.pos(delta)
        sell = cp.pos(-delta)
        roundtrip = (brokerage_bps + slippage_bps) * 1e-4
        tax = sell_tax_bps * 1e-4
        cost = roundtrip * cp.sum(buy + sell) + tax * cp.sum(sell)
        obj = obj - cost

    if use_cvar_penalty:
        obj = obj - cvar_penalty_w * cvar_expr

    prob = cp.Problem(cp.Maximize(obj), constr)

    solved = False
    for solver in _pick_solver_order():
        try:
            prob.solve(solver=solver, verbose=False)
            if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and w.value is not None:
                solved = True
                break
        except Exception:
            continue

    if (not solved) or (w.value is None):
        raise RuntimeError(f"Portfolio optimization failed: {prob.status}")

    w_val = np.asarray(w.value).reshape(-1)

    # A zero solution is valid. Never remove the requested risk penalty.
    if not np.isfinite(w_val).all() or np.max(np.abs(w_val)) > ls_bound+1e-5 or np.sum(np.abs(w_val)) > max_gross+1e-5:
        raise RuntimeError("Solver returned infeasible weights")
    if market_neutral and abs(w_val.sum())>1e-5:
        raise RuntimeError("Market neutrality constraint violated")
    if use_beta and abs(beta_vec@w_val-beta_target)>1e-5:
        raise RuntimeError("Beta constraint violated")
    return pd.Series(w_val, index=past_rets.columns)


# =========================================================
# 14) ✅ 產生 rebalance 日期（D/W/M/Q）
#     ✅ FIX：回傳「實際交易日」，不是 resample 的標籤日
# =========================================================
def get_rebalance_dates(dates: pd.DatetimeIndex, freq: str, every_n_days_if_d: int = 1) -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex(pd.to_datetime(dates)).sort_values()
    freq = str(freq).upper()

    if len(dates) == 0:
        return pd.DatetimeIndex([])

    if freq == "D":
        step = max(int(every_n_days_if_d), 1)
        return dates[::step]

    # ✅ 用 values 回傳「該週/該月/該季最後一個實際交易日」
    # s 的 value 直接放 dates 自己，resample 後 last() 的 value 就是實際交易日
    s = pd.Series(dates, index=dates)

    if freq == "W":
        r = s.resample("W-FRI").last().dropna()
        return pd.DatetimeIndex(r.values)

    if freq == "M":
        # 你原本用 "ME"；這裡回傳仍是「實際交易日」，規則用月末 resample
        r = s.groupby(s.index.to_period("M")).last().dropna()
        return pd.DatetimeIndex(r.values)

    if freq == "Q":
        r = s.groupby(s.index.to_period("Q")).last().dropna()
        return pd.DatetimeIndex(r.values)

    raise ValueError("REBAL_FREQ 只能是 'D','W','M','Q' 之一")


# =========================================================
# 15) ✅ 依指定頻率解權重（輸出只在 rebalance 日有一筆）
# =========================================================
def run_rebalance_weights(
    rets_test: pd.DataFrame,
    rank_csv_path: str,
    cache_npz_path: str,
    top_k: int = 3,
    lookback_days: int = 60,
    rebal_freq: str = "D",
    every_n_days_if_d: int = 1,
) -> pd.DataFrame:

    top_factors = load_top_factors_from_rank_csv(rank_csv_path, k=top_k)
    print("[INFO] top_factors:", top_factors)

    fac_panels = load_factor_panels_from_cache_npz(
        cache_npz_path=cache_npz_path,
        wanted_factors=top_factors,
        rets_index=rets_test.index,
        rets_cols=list(rets_test.columns),
        do_cs_zscore=True,
    )

    dates = rets_test.index.sort_values()

    # ✅ FIX：rebal_dates 現在是「實際交易日」
    rebal_dates = get_rebalance_dates(dates, rebal_freq, every_n_days_if_d=every_n_days_if_d)

    # 不能在資料太前面 rebalance（需要 lookback）
    rebal_dates = rebal_dates[rebal_dates >= dates[min(lookback_days, len(dates)-1)]]

    out = []
    prev_w = np.zeros(len(rets_test.columns), dtype=float)
    prev_cols = list(rets_test.columns)

    for d in rebal_dates:
        # ✅ FIX：d 已經是交易日，直接 get_loc，不用 nearest（避免錯位）
        try:
            t = dates.get_loc(d)
        except KeyError:
            # 理論上不會發生，保底處理
            continue

        # 用「d 當天之前」lookback（避免未來視）
        past = rets_test.iloc[t - lookback_days : t]
        if len(past) < 20:
            continue

        past_fac = {f: fac_panels[f].loc[past.index, past.columns] for f in top_factors}

        # 欄位變動時對齊 prev_w
        if list(past.columns) != prev_cols:
            mapper = {c: i for i, c in enumerate(prev_cols)}
            new_prev = np.zeros(len(past.columns), dtype=float)
            for j, c in enumerate(past.columns):
                if c in mapper:
                    new_prev[j] = prev_w[mapper[c]]
            prev_w = new_prev
            prev_cols = list(past.columns)

        w = solve_cvx_one_step(
            past_rets=past,
            past_factors=past_fac,
            factor_names=top_factors,
            alpha=CVAR_ALPHA,
            ls_bound=LS_BOUND,
            max_gross=MAX_GROSS,
            use_cvar_penalty=USE_CVAR_PENALTY,
            cvar_penalty_w=CVAR_PENALTY_W,
            use_beta=USE_BETA_CONSTRAINT,
            beta_target=TARGET_BETA,
            market_neutral=MARKET_NEUTRAL,
            ret_obj_weight=RET_OBJ_WEIGHT,
            fac_obj_weight=FAC_OBJ_WEIGHT,
            w_prev=prev_w,
            brokerage_bps=BROKERAGE_BPS,
            sell_tax_bps=SELL_TAX_BPS,
            slippage_bps=SLIPPAGE_BPS,
        )
        # ✅ 權重日期用「實際交易日 d」
        w.name = d
        out.append(w)

        prev_w = w.values.astype(float)
        prev_cols = list(w.index)

    if len(out) == 0:
        return pd.DataFrame()

    w_df = pd.concat(out, axis=1).T
    w_df.index = pd.to_datetime(w_df.index)
    return w_df.sort_index()


# =========================================================
# 16) 回測（用前一日權重交易 + 台股成本）
# =========================================================
def compute_strategy_returns_tw_cost(
    daily_rets: pd.DataFrame,
    daily_w: pd.DataFrame,
    brokerage_bps: float = 14.25,
    sell_tax_bps: float = 30.0,
    slippage_bps: float = 0.0,
    clip_returns: bool = False,
    clip_range: tuple = (-0.15, 0.15),
) -> pd.Series:

    daily_rets = daily_rets.sort_index()
    daily_w = (
        daily_w.reindex(index=daily_rets.index, method="ffill")
              .reindex(columns=daily_rets.columns)
              .fillna(0.0)
    )

    # 用前一日權重執行（避免未來視）
    w_exec = daily_w.shift(1).fillna(0.0)

    # 策略報酬
    strat = (w_exec * daily_rets.fillna(0.0)).sum(axis=1)

    # 成本：用執行權重變化近似 turnover
    dw = w_exec - w_exec.shift(1).fillna(0.0)
    buy_turn  = dw.clip(lower=0.0).sum(axis=1)
    sell_turn = (-dw).clip(lower=0.0).sum(axis=1)

    # ✅ 成本 = (手續費 + 滑價)*買賣 + 交易稅*賣出
    roundtrip = (brokerage_bps + slippage_bps) * 1e-4
    tax = sell_tax_bps * 1e-4
    fee = roundtrip * (buy_turn + sell_turn) + tax * sell_turn
    strat = strat - fee

    if clip_returns:
        strat = strat.clip(clip_range[0], clip_range[1])

    return strat

def build_market_return(daily_rets: pd.DataFrame) -> pd.Series:
    return daily_rets.mean(axis=1).fillna(0.0)

def performance_metrics(strat_ret: pd.Series,
                        mkt_ret: pd.Series,
                        trading_days: int = 252,
                        risk_free_annual: float = 0.01) -> dict:
    strat_ret = strat_ret.dropna()
    mkt_ret = mkt_ret.reindex(strat_ret.index).fillna(0.0)
    if strat_ret.empty:
        return {}

    rf_daily = (1 + risk_free_annual) ** (1 / trading_days) - 1

    # =========================================================
    # ✅ FIX：改成「單利」NAV
    # - 原本：nav = (1 + strat_ret).cumprod()
    # - 現在：nav = 1 + strat_ret.cumsum()
    # =========================================================
    nav = 1.0 + strat_ret.cumsum()

    T = len(strat_ret)

    # =========================================================
    # ✅ FIX：改成「單利」年化報酬
    # - 原本：ann_return = nav.iloc[-1] ** (trading_days / T) - 1   (複利)
    # - 現在：ann_return = 平均日報酬 * 交易日數   (單利)
    # =========================================================
    ann_return = strat_ret.mean() * trading_days

    vol_daily = strat_ret.std(ddof=0)
    ann_vol = vol_daily * np.sqrt(trading_days)

    # ✅ NEW：風報比（年化報酬 / 年化波動；不扣 rf，扣 rf 的版本就是 sharpe）
    risk_reward = ann_return / (ann_vol + 1e-12)

    excess_daily = strat_ret - rf_daily
    sharpe = (excess_daily.mean() / (vol_daily + 1e-12)) * np.sqrt(trading_days)

    roll_max = nav.cummax().clip(lower=1.0)
    dd = (roll_max - nav) / (roll_max + 1e-12)
    mdd = dd.max()
    calmar = ann_return / (mdd + 1e-12)

    tmp = pd.concat([strat_ret, mkt_ret], axis=1, keys=["rp", "rm"]).dropna()
    if tmp.empty:
        beta = np.nan
        alpha_annual = np.nan
    else:
        X = tmp["rm"].values.reshape(-1, 1)
        y = tmp["rp"].values
        reg = LinearRegression().fit(X, y)
        beta = float(reg.coef_[0])
        alpha_daily = float(reg.intercept_)

        # =========================================================
        # ✅ FIX：改成「單利」年化 alpha
        # - 原本：alpha_annual = (1 + alpha_daily) ** trading_days - 1 (複利)
        # - 現在：alpha_annual = alpha_daily * trading_days            (單利)
        # =========================================================
        alpha_annual = alpha_daily * trading_days

    return {
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "risk_reward": risk_reward,  # ✅ NEW
        "sharpe": sharpe,
        "mdd": mdd,
        "calmar": calmar,
        "beta": beta,
        "alpha_annual": alpha_annual,
        "cum_return": nav.iloc[-1] - 1,  # 單利累積報酬 = sum(strat_ret)
    }

def plot_equity(strat_ret: pd.Series, mkt_ret: pd.Series, title: str):
    # =========================================================
    # ✅ FIX：改成「單利」NAV
    # - 原本：nav_s = (1 + strat_ret).cumprod()
    # - 現在：nav_s = 1 + strat_ret.cumsum()
    # =========================================================
    nav_s = 1.0 + strat_ret.cumsum()

    # =========================================================
    # ✅ FIX：market 也用單利 NAV
    # - 原本：nav_m = (1 + mkt_ret.reindex(nav_s.index).fillna(0.0)).cumprod()
    # - 現在：nav_m = 1 + mkt_ret(對齊後).cumsum()
    # =========================================================
    nav_m = 1.0 + mkt_ret.reindex(nav_s.index).fillna(0.0).cumsum()

    plt.figure(figsize=(10, 5))
    plt.plot(nav_s.index, nav_s.values, label="Strategy")
    plt.plot(nav_m.index, nav_m.values, label="Market (eq)")
    plt.grid(True)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    return plt.gcf()


# =========================================================
# 17) ✅ 直接執行回測
# =========================================================
