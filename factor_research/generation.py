# ============================================================
# dual_logit_generative_factor_model__electronics_only.ipynb
# （把這整段當作一個 .py 也能跑）
# ------------------------------------------------------------
# Input: configurable OHLCV workbook
# ✅ 雙 logit（1) 選 operator、2) 選資料/因子）
# ✅ operator 集合 = 你給的那套 + 加減乘除
# ✅ 因子池 = OHLCV 原始資料 +（可選）alpha_001~alpha_292（只會收「你有定義且可算出來」的）
# ✅ Reward = daily Spearman rank IC(f_t, r_{t+1}) 的平均
# ============================================================

from __future__ import annotations
from . import screening
import os, json, math, typing as T
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ------------------------------------------------------------
# 路徑與設定
# ------------------------------------------------------------
XLSX_PATH = os.environ.get("FACTOR_DATA_XLSX", "data/ohlcv.xlsx")
OUT_DIR = "dual_logit_out"

CFG = dict(
    seed=123,
    episodes=600,
    max_depth=6,
    min_depth=2,
    top_k=25,

    lr=0.05,
    temperature=1.0,
    baseline_beta=0.90,

    include_alphas=True,
    alpha_max_i=292,
    max_alpha_keep=200,  # 因子池太大會難學，先 cap
)

EPS = 1e-12


# ============================================================
# 1) 你原本的 operator 定義（原封不動 + 新增加減乘除）
# ============================================================

def _broadcast_like(x, like):
    """Align labeled inputs without using a future observation as a scalar."""
    if isinstance(like, pd.DataFrame):
        if isinstance(x, pd.DataFrame):
            return x.reindex(index=like.index, columns=like.columns)
        if isinstance(x, pd.Series):
            by_asset = x.index.equals(like.columns)
            by_time = x.index.equals(like.index)
            if by_asset == by_time:
                raise ValueError("Series axis is ambiguous or unaligned")
            if by_asset:
                arr = np.broadcast_to(x.to_numpy()[None, :], like.shape)
            else:
                arr = np.broadcast_to(x.to_numpy()[:, None], like.shape)
            return pd.DataFrame(arr.copy(), index=like.index, columns=like.columns)
        return pd.DataFrame(float(x), index=like.index, columns=like.columns)
    if isinstance(like, pd.Series):
        if isinstance(x, pd.Series):
            return x.reindex(like.index)
        if isinstance(x, pd.DataFrame):
            raise ValueError("Cannot implicitly collapse a DataFrame")
        return pd.Series(float(x), index=like.index)
    return x

def IF(cond, a, b):
    if isinstance(cond, pd.DataFrame):
        aa = _broadcast_like(a, cond)
        bb = _broadcast_like(b, cond)
        return aa.where(cond, bb)
    if isinstance(cond, pd.Series):
        aa = _broadcast_like(a, cond)
        bb = _broadcast_like(b, cond)
        return aa.where(cond, bb)
    return a if bool(cond) else b

def SAFE_DIV(a, b, eps: float = EPS):
    if isinstance(a, (pd.Series, pd.DataFrame)) or isinstance(b, (pd.Series, pd.DataFrame)):
        if isinstance(b, (pd.Series, pd.DataFrame)):
            bb = b.replace(0, np.nan)
            return a / (bb + eps)
        return a / (float(b) + eps)
    return float(a) / (float(b) + eps)

def LOG(x, eps: float = EPS):
    if isinstance(x, (pd.Series, pd.DataFrame)):
        return np.log(x.clip(lower=eps))
    return np.log(max(float(x), eps))

def ABS(x): return np.abs(x)
def SIGN(x): return np.sign(x)
def MAX(A, B): return np.maximum(A, B)
def MIN(A, B): return np.minimum(A, B)

# ✅ 你要求「再加上加減乘除」：確保可吃 DF/Series/scalar 混用
def ADD(A, B):
    if isinstance(A, (pd.DataFrame, pd.Series)) or isinstance(B, (pd.DataFrame, pd.Series)):
        like = A if isinstance(A, (pd.DataFrame, pd.Series)) else B
        AA = _broadcast_like(A, like)
        BB = _broadcast_like(B, like)
        return AA + BB
    return float(A) + float(B)

def SUB(A, B):
    if isinstance(A, (pd.DataFrame, pd.Series)) or isinstance(B, (pd.DataFrame, pd.Series)):
        like = A if isinstance(A, (pd.DataFrame, pd.Series)) else B
        AA = _broadcast_like(A, like)
        BB = _broadcast_like(B, like)
        return AA - BB
    return float(A) - float(B)

def MUL(A, B):
    if isinstance(A, (pd.DataFrame, pd.Series)) or isinstance(B, (pd.DataFrame, pd.Series)):
        like = A if isinstance(A, (pd.DataFrame, pd.Series)) else B
        AA = _broadcast_like(A, like)
        BB = _broadcast_like(B, like)
        return AA * BB
    return float(A) * float(B)

def DIV(A, B):
    return SAFE_DIV(A, B)

# ---------------------------------------------------------
# 1) 橫截面運算
# ---------------------------------------------------------
def RANK(x: pd.DataFrame | pd.Series):
    if isinstance(x, pd.DataFrame):
        return x.rank(axis=1, pct=True)
    return x.rank(pct=True)

def SCALE(x: pd.DataFrame | pd.Series, a: float = 1.0):
    if isinstance(x, pd.DataFrame):
        denom = x.abs().sum(axis=1).replace(0, np.nan)
        return x.mul(a / denom, axis=0)
    denom = x.abs().sum()
    if denom == 0 or np.isnan(denom):
        return x * 0.0
    return x * (a / denom)

# ---------------------------------------------------------
# 2) 時間序列運算
# ---------------------------------------------------------
def _as_int_window(d: float) -> int:
    window = int(np.floor(float(d)))
    if window < 1:
        raise ValueError("Window must be positive")
    return window

def DELAY(x, d: float):
    d = _as_int_window(d)
    return x.shift(d)

def DELTA(x, d: float):
    d = _as_int_window(d)
    return x - x.shift(d)

def SUM(x, d: float):
    d = _as_int_window(d)
    return x.rolling(window=d, min_periods=d).sum()

def MEAN(x, d: float):
    d = _as_int_window(d)
    return x.rolling(window=d, min_periods=d).mean()

def STD(x, d: float):
    d = _as_int_window(d)
    return x.rolling(window=d, min_periods=d).std(ddof=0)

def PROD(x, d: float):
    d = _as_int_window(d)
    return x.rolling(window=d, min_periods=d).apply(np.prod, raw=True)

def SUMAC(x):
    return x.cumsum()

# ---------------------------------------------------------
# 3) 相關性
# ---------------------------------------------------------
def CORR(x, y, d: float):
    d = _as_int_window(d)
    return x.rolling(window=d, min_periods=d).corr(y)

def COV(x, y, d: float):
    d = _as_int_window(d)
    return x.rolling(window=d, min_periods=d).cov(y)

# ---------------------------------------------------------
# 4) decay_linear
# ---------------------------------------------------------
def DECAYLINEAR(x, d: float):
    d = _as_int_window(d)
    if d <= 0:
        raise ValueError("d must be positive")
    w = np.arange(1, d + 1, dtype=float)
    w = w / w.sum()

    def _apply(arr: np.ndarray) -> float:
        arr = np.asarray(arr, dtype=float)
        mask = np.isfinite(arr)
        if not mask.any():
            return np.nan
        ww = w[mask]
        ww = ww / ww.sum()
        return float(np.dot(arr[mask], ww))

    return x.rolling(window=d, min_periods=d).apply(_apply, raw=True)

# ---------------------------------------------------------
# 5) ts min/max/arg/rank
# ---------------------------------------------------------
def TSMIN(x, d: float):
    d = _as_int_window(d)
    return x.rolling(window=d, min_periods=d).min()

def TSMAX(x, d: float):
    d = _as_int_window(d)
    return x.rolling(window=d, min_periods=d).max()

def HIGHDAY(x, d: float):
    d = _as_int_window(d)
    def _argmax(arr: np.ndarray) -> float:
        arr = np.asarray(arr, dtype=float)
        if not np.isfinite(arr).any():
            return np.nan
        idx = int(np.nanargmax(arr))
        return float(len(arr) - 1 - idx)
    return x.rolling(window=d, min_periods=d).apply(_argmax, raw=True)

def LOWDAY(x, d: float):
    d = _as_int_window(d)
    def _argmin(arr: np.ndarray) -> float:
        arr = np.asarray(arr, dtype=float)
        if not np.isfinite(arr).any():
            return np.nan
        idx = int(np.nanargmin(arr))
        return float(len(arr) - 1 - idx)
    return x.rolling(window=d, min_periods=d).apply(_argmin, raw=True)

def TSRANK(x, d: float):
    d = _as_int_window(d)
    def _tsr(arr: np.ndarray) -> float:
        arr = np.asarray(arr, dtype=float)
        if not np.isfinite(arr).any():
            return np.nan
        last = arr[-1]
        if not np.isfinite(last):
            return np.nan
        s = pd.Series(arr).dropna()
        r = s.rank(pct=True)
        return float(r.iloc[-1])
    return x.rolling(window=d, min_periods=d).apply(_tsr, raw=True)

# ---------------------------------------------------------
# 6) count / sumif / filter
# ---------------------------------------------------------
def COUNT(condition, n: float):
    n = _as_int_window(n)
    return condition.astype(float).rolling(window=n, min_periods=n).sum()

def SUMIF(A, n: float, condition):
    n = _as_int_window(n)
    return A.where(condition).rolling(window=n, min_periods=n).sum()

def FILTER(A, condition):
    return A.where(condition)

# ---------------------------------------------------------
# 7) signedpower
# ---------------------------------------------------------
def SIGNEDPOWER(x, a: float):
    return np.sign(x) * (np.abs(x) ** a)

# ---------------------------------------------------------
# 8) 產業中性化（保留）
# ---------------------------------------------------------
def INDNEUTRALIZE(x: pd.DataFrame, g: pd.Series | dict) -> pd.DataFrame:
    if not isinstance(x, pd.DataFrame):
        raise ValueError("INDNEUTRALIZE expects DataFrame")
    if not isinstance(g, pd.Series):
        g = pd.Series(g, index=x.columns)
    g = g.reindex(x.columns)

    def _demean_row(row: pd.Series) -> pd.Series:
        tmp = pd.DataFrame({"x": row, "g": g})
        mu = tmp.groupby("g")["x"].transform("mean")
        return row - mu.values

    return x.apply(_demean_row, axis=1)

class IndClass:
    SECTOR = "sector"
    INDUSTRY = "industry"
    SUBINDUSTRY = "subindustry"

# ---------------------------------------------------------
# 9) 回歸
# ---------------------------------------------------------
def REGBETA(A, B, n: float):
    n = _as_int_window(n)
    cov_ab = COV(A, B, n)
    var_b = STD(B, n) ** 2
    return SAFE_DIV(cov_ab, var_b)

def REGRESI(A, B, n: float):
    n = _as_int_window(n)
    beta = REGBETA(A, B, n)
    alpha = MEAN(A, n) - beta * MEAN(B, n)
    fitted = alpha + beta * B
    return A - fitted

def REGBETA_TIME(Y, n: float):
    n = _as_int_window(n)
    t = np.arange(1, n + 1, dtype=float)
    t_mean = t.mean()
    t_dm = t - t_mean
    var_t = float((t_dm ** 2).sum())

    def _beta(arr):
        arr = np.asarray(arr, dtype=float)
        if not np.isfinite(arr).all():
            return np.nan
        y_dm = arr - arr.mean()
        cov = float((y_dm * t_dm).sum())
        return cov / var_t if var_t != 0 else np.nan

    return Y.rolling(window=n, min_periods=n).apply(_beta, raw=True)

# ---------------------------------------------------------
# 10) 平滑
# ---------------------------------------------------------
def SMA(A, n: float, m: float):
    n = float(n); m = float(m)
    alpha = m / n

    def _sma_series(s: pd.Series) -> pd.Series:
        y = np.full(len(s), np.nan, dtype=float)
        for i, val in enumerate(s.values):
            if np.isnan(val):
                continue
            if i == 0 or np.isnan(y[i - 1]):
                y[i] = val
            else:
                y[i] = alpha * val + (1 - alpha) * y[i - 1]
        return pd.Series(y, index=s.index)

    if isinstance(A, pd.DataFrame):
        return A.apply(_sma_series, axis=0)
    return _sma_series(A)

def WMA(A, n: float):
    n = _as_int_window(n)
    w = 0.9 ** np.arange(n)
    w = w / w.sum()

    def _wma(arr: np.ndarray) -> float:
        arr = np.asarray(arr, dtype=float)
        if not np.isfinite(arr).all():
            return np.nan
        return float(np.dot(arr, w[::-1]))

    return A.rolling(window=n, min_periods=n).apply(_wma, raw=True)

# ---------------------------------------------------------
# 11) 全域資料（alpha 會用）
# ---------------------------------------------------------
OPEN = HIGH = LOW = CLOSE = VWAP = VOLUME = AMOUNT = None
BENCH_OPEN = BENCH_CLOSE = MKT = SMB = HML = CAP = None
IND_SECTOR = IND_INDUSTRY = IND_SUBINDUSTRY = None
RET = DTM = DBM = None
ADV5 = ADV10 = ADV15 = ADV20 = ADV30 = ADV40 = ADV50 = ADV60 = None
ADV81 = ADV120 = ADV150 = ADV180 = None

def _RET_from_close(CLOSE_):
    return CLOSE_ / DELAY(CLOSE_, 1) - 1.0

def _DTM_from_ohlc(OPEN_, HIGH_):
    open_lag = DELAY(OPEN_, 1)
    cond = (OPEN_ <= open_lag)
    up1 = HIGH_ - OPEN_
    up2 = OPEN_ - open_lag
    val = MAX(up1, up2)
    return val.where(~cond, 0.0)

def _DBM_from_ohlc(OPEN_, LOW_):
    open_lag = DELAY(OPEN_, 1)
    cond = (OPEN_ >= open_lag)
    dn1 = OPEN_ - LOW_
    dn2 = OPEN_ - open_lag
    val = MAX(dn1, dn2)
    return val.where(~cond, 0.0)

def set_data(data: dict):
    global OPEN, HIGH, LOW, CLOSE, VWAP, VOLUME, AMOUNT
    global BENCH_OPEN, BENCH_CLOSE, MKT, SMB, HML, CAP
    global IND_SECTOR, IND_INDUSTRY, IND_SUBINDUSTRY
    global RET, DTM, DBM
    global ADV5, ADV10, ADV15, ADV20, ADV30, ADV40, ADV50, ADV60, ADV81, ADV120, ADV150, ADV180

    def _get(*keys, default=None):
        for k in keys:
            if k in data and data[k] is not None:
                return data[k]
        return default

    OPEN   = _get("OPEN", "open")
    HIGH   = _get("HIGH", "high")
    LOW    = _get("LOW", "low")
    CLOSE  = _get("CLOSE", "close")
    VOLUME = _get("VOLUME", "volume")

    VWAP = _get("VWAP", "vwap", default=None)
    if VWAP is None:
        VWAP = (HIGH + LOW + CLOSE) / 3.0

    AMOUNT = _get("AMOUNT", "amount", default=None)
    if AMOUNT is None:
        AMOUNT = CLOSE * VOLUME

    BENCH_OPEN  = _get("BENCH_OPEN", "bench_open", "benchmark_open", default=None)
    BENCH_CLOSE = _get("BENCH_CLOSE", "bench_close", "benchmark_close", default=None)

    MKT = _get("MKT", "mkt", default=None)
    SMB = _get("SMB", "smb", default=None)
    HML = _get("HML", "hml", default=None)
    CAP = _get("CAP", "cap", default=None)

    def _to_series(x):
        if x is None: return None
        if isinstance(x, pd.Series): return x
        return pd.Series(x)

    IND_SECTOR      = _to_series(_get("IND_SECTOR", "ind_sector", default=None))
    IND_INDUSTRY    = _to_series(_get("IND_INDUSTRY", "ind_industry", default=None))
    IND_SUBINDUSTRY = _to_series(_get("IND_SUBINDUSTRY", "ind_subindustry", default=None))

    if IND_SECTOR is not None:
        IND_SECTOR = IND_SECTOR.reindex(CLOSE.columns)
    if IND_INDUSTRY is not None:
        IND_INDUSTRY = IND_INDUSTRY.reindex(CLOSE.columns)
    if IND_SUBINDUSTRY is not None:
        IND_SUBINDUSTRY = IND_SUBINDUSTRY.reindex(CLOSE.columns)

    RET = _RET_from_close(CLOSE)
    DTM = _DTM_from_ohlc(OPEN, HIGH)
    DBM = _DBM_from_ohlc(OPEN, LOW)

    ADV5   = MEAN(VOLUME, 5)
    ADV10  = MEAN(VOLUME, 10)
    ADV15  = MEAN(VOLUME, 15)
    ADV20  = MEAN(VOLUME, 20)
    ADV30  = MEAN(VOLUME, 30)
    ADV40  = MEAN(VOLUME, 40)
    ADV50  = MEAN(VOLUME, 50)
    ADV60  = MEAN(VOLUME, 60)
    ADV81  = MEAN(VOLUME, 81)
    ADV120 = MEAN(VOLUME, 120)
    ADV150 = MEAN(VOLUME, 150)
    ADV180 = MEAN(VOLUME, 180)

def IndNeutralize(x: pd.DataFrame, level: str):
    if level == IndClass.SECTOR:
        return x * np.nan if IND_SECTOR is None else INDNEUTRALIZE(x, IND_SECTOR)
    if level == IndClass.INDUSTRY:
        return x * np.nan if IND_INDUSTRY is None else INDNEUTRALIZE(x, IND_INDUSTRY)
    if level == IndClass.SUBINDUSTRY:
        return x * np.nan if IND_SUBINDUSTRY is None else INDNEUTRALIZE(x, IND_SUBINDUSTRY)
    raise ValueError("level must be IndClass.SECTOR/INDUSTRY/SUBINDUSTRY")


# ============================================================
# 2) 讀 Excel：自動找 OPEN/HIGH/LOW/CLOSE/VOLUME sheet + 清洗 + cache
# ============================================================

CLEAN_CACHE_NPZ = os.path.join(OUT_DIR, "cleaned_ohlcv_cache.npz")

def _clean_col_name(s: str) -> str:
    s = "" if s is None else str(s)
    s = s.strip().lstrip("'").strip()
    if " - " in s:
        s = s.split(" - ", 1)[0].strip()
    return s

def _read_df_sheet_and_normalize_cols(path: str, sheet: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet, index_col=0)
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df.loc[df.index.notna()].sort_index()
    if df.index.has_duplicates:
        raise ValueError(f"Duplicate dates in {sheet}")
    df.columns = [_clean_col_name(c) for c in df.columns]
    df = df.apply(pd.to_numeric, errors="coerce").astype(float)
    if df.columns.duplicated().any():
        df = df.T.groupby(level=0).mean().T
    return df

def _save_clean_cache(npz_path: str, open_, high_, low_, close_, vol_, rets_):
    np.savez(
        npz_path,
        dates=np.array(close_.index, dtype="datetime64[ns]"),
        assets=np.array(close_.columns, dtype=object),
        open=open_.values.astype(float),
        high=high_.values.astype(float),
        low=low_.values.astype(float),
        close=close_.values.astype(float),
        volume=vol_.values.astype(float),
        returns=rets_.values.astype(float),
        meta=np.array([json.dumps({
            "note": "returns computed from CLOSE pct_change, not from RETURN sheet"
        }, ensure_ascii=False)], dtype=object),
    )

def _load_clean_cache(npz_path: str):
    d = np.load(npz_path, allow_pickle=True)
    idx = pd.DatetimeIndex(pd.to_datetime(d["dates"]))
    cols = pd.Index(list(d["assets"].tolist()), dtype=str)

    def mk(name):
        return pd.DataFrame(d[name], index=idx, columns=cols)

    return mk("open"), mk("high"), mk("low"), mk("close"), mk("volume"), mk("returns")

def _find_sheet(xlsx_path: str, candidates: list[str]) -> str | None:
    xls = pd.ExcelFile(xlsx_path)
    names = xls.sheet_names
    lower_map = {n.lower(): n for n in names}
    # exact
    for c in candidates:
        if c in names:
            return c
    # case-insensitive
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    # fuzzy contains
    for c in candidates:
        cl = c.lower()
        for n in names:
            if cl in n.lower():
                return n
    return None

def load_and_set_data_from_excel(
    xlsx_path: str,
    drop_allna_assets: bool = False,
    min_valid_ratio_price: float = 0.30,
    ffill_ohlc: bool = False,
    ffill_limit: int = 5,
    use_clean_cache: bool = False,
    force_rebuild_clean: bool = False,
):
    if use_clean_cache and (not force_rebuild_clean) and os.path.exists(CLEAN_CACHE_NPZ):
        open_, high_, low_, close_, vol_, rets_ = _load_clean_cache(CLEAN_CACHE_NPZ)
        set_data({"open": open_, "high": high_, "low": low_, "close": close_, "volume": vol_})
        return open_, high_, low_, close_, vol_, rets_

    sh_open  = _find_sheet(xlsx_path, ["OPEN", "開盤", "開盤價"])
    sh_high  = _find_sheet(xlsx_path, ["HIGH", "最高", "最高價"])
    sh_low   = _find_sheet(xlsx_path, ["LOW", "最低", "最低價"])
    sh_close = _find_sheet(xlsx_path, ["CLOSE", "收盤", "收盤價"])
    sh_vol   = _find_sheet(xlsx_path, ["VOLUME", "成交量", "交易量"])

    if any(s is None for s in [sh_open, sh_high, sh_low, sh_close, sh_vol]):
        xls = pd.ExcelFile(xlsx_path)
        raise RuntimeError(
            "找不到必要的 OPEN/HIGH/LOW/CLOSE/VOLUME sheet。\n"
            f"目前 sheets={xls.sheet_names}\n"
            f"找到：open={sh_open}, high={sh_high}, low={sh_low}, close={sh_close}, volume={sh_vol}"
        )

    open_  = _read_df_sheet_and_normalize_cols(xlsx_path, sh_open)
    high_  = _read_df_sheet_and_normalize_cols(xlsx_path, sh_high)
    low_   = _read_df_sheet_and_normalize_cols(xlsx_path, sh_low)
    close_ = _read_df_sheet_and_normalize_cols(xlsx_path, sh_close)
    vol_   = _read_df_sheet_and_normalize_cols(xlsx_path, sh_vol)

    common_dates = open_.index
    for df in [high_, low_, close_, vol_]:
        common_dates = common_dates.intersection(df.index)
    common_dates = common_dates.sort_values()

    common_cols = open_.columns
    for df in [high_, low_, close_, vol_]:
        common_cols = common_cols.intersection(df.columns)
    common_cols = common_cols.sort_values()
    if len(common_dates) < 3 or len(common_cols) < 2:
        raise ValueError("Insufficient overlapping dates/assets")

    open_  = open_.loc[common_dates, common_cols]
    high_  = high_.loc[common_dates, common_cols]
    low_   = low_.loc[common_dates, common_cols]
    close_ = close_.loc[common_dates, common_cols]
    vol_   = vol_.loc[common_dates, common_cols]

    if drop_allna_assets:
        valid_ratio = close_.iloc[:max(1, int((len(close_)-1)*0.6))].notna().mean(axis=0)
        keep = valid_ratio >= float(min_valid_ratio_price)
        open_  = open_.loc[:, keep]
        high_  = high_.loc[:, keep]
        low_   = low_.loc[:, keep]
        close_ = close_.loc[:, keep]
        vol_   = vol_.loc[:, keep]

    if ffill_ohlc:
        open_  = open_.ffill(limit=ffill_limit)
        high_  = high_.ffill(limit=ffill_limit)
        low_   = low_.ffill(limit=ffill_limit)
        close_ = close_.ffill(limit=ffill_limit)
        vol_   = vol_.ffill(limit=ffill_limit)

    rets_ = close_.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)

    set_data({"open": open_, "high": high_, "low": low_, "close": close_, "volume": vol_})

    if use_clean_cache:
        _save_clean_cache(CLEAN_CACHE_NPZ, open_, high_, low_, close_, vol_, rets_)

    return open_, high_, low_, close_, vol_, rets_


# ============================================================
# 3) Alpha 函數（因子池第二個 logit 會選）
# ============================================================

CLIP_ABS = 1e150  # 非常寬鬆：不影響正常價量尺度，但可避免平方/乘積導致 float64 overflow

def _sanitize_df(df: pd.DataFrame, clip_abs: float = CLIP_ABS) -> pd.DataFrame:
    """inf -> NaN，並把有限值 clip 到超大範圍避免後續 std/corr 的 overflow warning"""
    if df is None or (not isinstance(df, pd.DataFrame)):
        return df
    out = df.replace([np.inf, -np.inf], np.nan)
    return out.clip(lower=-clip_abs, upper=clip_abs)

# ✅ [FIX] count-based std：避免 numpy nanvar/nanstd 的 dof warning
def _panel_ok(df: pd.DataFrame, min_finite_ratio=0.30, min_cs_std=1e-9) -> bool:
    if df is None or (not isinstance(df, pd.DataFrame)) or df.size == 0:
        return False

    df2 = _sanitize_df(df)
    arr = df2.to_numpy(dtype=float, copy=False)

    finite = np.isfinite(arr)
    fr = float(finite.mean())
    if fr < float(min_finite_ratio):
        return False

    cnt = finite.sum(axis=1)  # 每天有效橫截面個數
    if np.all(cnt == 0):
        return False

    sum_ = np.where(finite, arr, 0.0).sum(axis=1)
    denom = np.where(cnt > 0, cnt, 1)
    mu = sum_ / denom

    dm = arr - mu[:, None]
    sq = np.where(finite, dm * dm, 0.0).sum(axis=1)
    var = sq / denom
    cs_std = np.sqrt(var)
    cs_std = np.where(cnt > 0, cs_std, np.nan)

    if not np.isfinite(cs_std).any():
        return False

    if float(np.nanmean(cs_std)) < float(min_cs_std):
        return False

    return True

def compute_all_available_alphas(alpha_max_i: int = 292, train_end: int | None = None) -> dict[str, pd.DataFrame]:
    """
    會去 globals() 找 alpha_001~alpha_292
    找到就算；算完如果不是 DataFrame 或資料品質太差就丟掉
    """
    out = {}
    for i in range(1, int(alpha_max_i) + 1):
        fn = getattr(screening, f"alpha_{i:03d}", None)
        if i in screening.PLACEHOLDER_IDS:
            continue
        if fn is None or (not callable(fn)):
            continue
        try:
            val = fn()
        except Exception:
            continue
        if isinstance(val, pd.DataFrame) and _panel_ok(val.iloc[:train_end], 0.30):
            out[f"alpha_{i:03d}"] = val.astype(float)
    return out


# ============================================================
# 4) 雙 logit 生成式模型（operator logit + data logit）
# ============================================================

# ✅ [FIX] count-based zscore：避免 nanstd/nanvar dof warning
def zscore_cs(df: pd.DataFrame) -> pd.DataFrame:
    """橫截面 z-score（每一天 across assets），count-based mean/std 避免 dof warning"""
    df2 = _sanitize_df(df)
    arr = df2.to_numpy(dtype=float, copy=False)

    finite = np.isfinite(arr)
    cnt = finite.sum(axis=1, keepdims=True)  # (T,1)

    sum_ = np.where(finite, arr, 0.0).sum(axis=1, keepdims=True)
    denom = np.where(cnt > 0, cnt, 1)        # 避免除零
    mu = sum_ / denom

    dm = arr - mu
    sq = np.where(finite, dm * dm, 0.0).sum(axis=1, keepdims=True)
    var = sq / denom
    sd = np.sqrt(var)

    bad = (cnt <= 0) | (~np.isfinite(sd)) | (sd <= 0)
    sd = np.where(bad, np.nan, sd)

    z = (arr - mu) / sd
    z[~np.isfinite(z)] = np.nan

    return pd.DataFrame(z, index=df.index, columns=df.columns)

def _reward_rank_ic(f: pd.DataFrame, ret_next: pd.DataFrame, min_cs: int = 10) -> float:
    """Reward = mean_t corr(rank(f_t), rank(r_{t+1}))  （Spearman）"""
    f = f.reindex_like(ret_next)
    ics = []
    for t in f.index:
        ft = f.loc[t]
        rt = ret_next.loc[t]
        m = ft.notna() & rt.notna()
        n = int(m.sum())
        if n < int(min_cs):
            continue

        ra = ft[m].rank(method="average").to_numpy(dtype=float)
        rb = rt[m].rank(method="average").to_numpy(dtype=float)

        sa = np.nanstd(ra, ddof=0)
        sb = np.nanstd(rb, ddof=0)
        if (not np.isfinite(sa)) or (not np.isfinite(sb)) or (sa <= 0) or (sb <= 0):
            continue

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            ic = float(np.corrcoef(ra, rb)[0, 1])

        if np.isfinite(ic):
            ics.append(ic)

    return float(np.mean(ics)) if len(ics) >= max(2, int(np.ceil(0.3 * len(f)))) else float("nan")

# ------------------------------------------------------------
# operator action space（你那套 + 四則運算）
# ------------------------------------------------------------
def make_op_actions():
    W = [3, 5, 10, 20, 60]
    D = [1, 2, 3, 5, 10]
    A = [1.0, 2.0]

    ops = []
    # unary
    ops.append(dict(name="id", arity="unary", fn=lambda x: x))
    ops.append(dict(name="rank", arity="unary", fn=lambda x: RANK(x)))
    ops.append(dict(name="scale", arity="unary", fn=lambda x: SCALE(x, 1.0)))
    ops.append(dict(name="abs", arity="unary", fn=lambda x: ABS(x)))
    ops.append(dict(name="log", arity="unary", fn=lambda x: LOG(x)))
    ops.append(dict(name="sumac", arity="unary", fn=lambda x: SUMAC(x)))

    for d in D:
        ops.append(dict(name=f"delay_{d}", arity="unary", fn=(lambda dd: (lambda x: DELAY(x, dd)))(d)))
        ops.append(dict(name=f"delta_{d}", arity="unary", fn=(lambda dd: (lambda x: DELTA(x, dd)))(d)))

    for w in W:
        ops.append(dict(name=f"mean_{w}", arity="unary", fn=(lambda ww: (lambda x: MEAN(x, ww)))(w)))
        ops.append(dict(name=f"std_{w}", arity="unary", fn=(lambda ww: (lambda x: STD(x, ww)))(w)))
        ops.append(dict(name=f"sum_{w}", arity="unary", fn=(lambda ww: (lambda x: SUM(x, ww)))(w)))
        ops.append(dict(name=f"prod_{w}", arity="unary", fn=(lambda ww: (lambda x: PROD(x, ww)))(w)))
        ops.append(dict(name=f"decay_{w}", arity="unary", fn=(lambda ww: (lambda x: DECAYLINEAR(x, ww)))(w)))
        ops.append(dict(name=f"tsrank_{w}", arity="unary", fn=(lambda ww: (lambda x: TSRANK(x, ww)))(w)))
        ops.append(dict(name=f"tsmin_{w}", arity="unary", fn=(lambda ww: (lambda x: TSMIN(x, ww)))(w)))
        ops.append(dict(name=f"tsmax_{w}", arity="unary", fn=(lambda ww: (lambda x: TSMAX(x, ww)))(w)))

    for a in A:
        ops.append(dict(name=f"signedpow_{a:g}", arity="unary", fn=(lambda aa: (lambda x: SIGNEDPOWER(x, aa)))(a)))

    # binary：✅四則運算 + corr/cov + max/min
    ops.append(dict(name="add", arity="binary", fn=lambda x, y: ADD(x, y)))
    ops.append(dict(name="sub", arity="binary", fn=lambda x, y: SUB(x, y)))
    ops.append(dict(name="mul", arity="binary", fn=lambda x, y: MUL(x, y)))
    ops.append(dict(name="div", arity="binary", fn=lambda x, y: DIV(x, y)))
    ops.append(dict(name="max", arity="binary", fn=lambda x, y: MAX(x, y)))
    ops.append(dict(name="min", arity="binary", fn=lambda x, y: MIN(x, y)))

    for w in W:
        ops.append(dict(name=f"corr_{w}", arity="binary", fn=(lambda ww: (lambda x, y: CORR(x, y, ww)))(w)))
        ops.append(dict(name=f"cov_{w}", arity="binary", fn=(lambda ww: (lambda x, y: COV(x, y, ww)))(w)))

    return ops

OP_ACTIONS = make_op_actions()
OP_DIM = len(OP_ACTIONS)
OP_IS_BINARY = np.array([op["arity"] == "binary" for op in OP_ACTIONS], dtype=bool)
OP_IS_UNARY = ~OP_IS_BINARY

def _safe_apply_unary(x: pd.DataFrame, op) -> pd.DataFrame:
    try:
        y = op["fn"](x)
        y = y if isinstance(y, pd.DataFrame) else (x * np.nan)
        return _sanitize_df(y)
    except Exception:
        return x * np.nan

def _safe_apply_binary(x: pd.DataFrame, y: pd.DataFrame, op) -> pd.DataFrame:
    try:
        z = op["fn"](x, y)
        if isinstance(z, np.ndarray):
            z = pd.DataFrame(z, index=x.index, columns=x.columns)
        z = z if isinstance(z, pd.DataFrame) else (x * np.nan)
        return _sanitize_df(z)
    except Exception:
        return x * np.nan

@dataclass
class DualLogitPolicy:
    n_depth: int
    n_data: int
    n_op: int
    lr: float = 0.05
    temperature: float = 1.0
    baseline_beta: float = 0.90
    seed: int = 123

    rng: np.random.Generator = field(default=None, init=False, repr=False)
    logits_op: np.ndarray = field(default=None, init=False, repr=False)
    logits_data: np.ndarray = field(default=None, init=False, repr=False)
    baseline: float = field(default=0.0, init=False)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.logits_op = np.zeros((self.n_depth, self.n_op), float)
        self.logits_data = np.zeros((self.n_depth, self.n_data), float)

    def _softmax_sample(self, logits: np.ndarray, mask: np.ndarray | None = None):
        if self.temperature <= 0:
            raise ValueError("Temperature must be positive")
        valid = np.ones(len(logits), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        if not valid.any():
            raise ValueError("No legal action")
        x = logits[valid] / self.temperature
        ex = np.exp(x - x.max())
        p = np.zeros(len(logits), dtype=float)
        p[valid] = ex / ex.sum()
        a = int(self.rng.choice(len(p), p=p))
        logp = float(np.log(p[a] + 1e-12))
        return a, logp, p

    def act(self, depth: int, allow_binary: bool):
        d = min(depth, self.n_depth - 1)

        op_mask = None if allow_binary else OP_IS_UNARY
        op_id, logp_op, p_op = self._softmax_sample(self.logits_op[d], mask=op_mask)

        data_id = None
        logp_data = 0.0
        p_data = None

        if depth == 0 or OP_IS_BINARY[op_id]:
            data_id, logp_data, p_data = self._softmax_sample(self.logits_data[d], mask=None)

        return dict(
            depth=d,
            op_id=op_id, logp_op=logp_op, p_op=p_op,
            data_id=data_id, logp_data=logp_data, p_data=p_data
        )

    def update(self, traj: list[dict], R: float):
        adv = float(R) - float(self.baseline)
        self.baseline = self.baseline_beta * self.baseline + (1 - self.baseline_beta) * float(R)

        if not traj:
            return

        for step in traj:
            d = step["depth"]
            op_id = step["op_id"]
            p_op = step["p_op"]

            grad_op = -p_op
            grad_op[op_id] += 1.0
            self.logits_op[d] += self.lr * adv * grad_op / self.temperature

            if step["data_id"] is not None:
                data_id = step["data_id"]
                p_data = step["p_data"]
                grad_data = -p_data
                grad_data[data_id] += 1.0
                self.logits_data[d] += self.lr * adv * grad_data / self.temperature


def evaluate_expression(pool, steps):
    """Replay the recorded operator/data trajectory on causal full history."""
    cur = None
    for j, (op_id, data_key) in enumerate(steps):
        op = OP_ACTIONS[op_id]
        if j == 0:
            cur = _safe_apply_unary(pool[data_key], op)
        elif op["arity"] == "unary":
            cur = _safe_apply_unary(cur, op)
        else:
            cur = _safe_apply_binary(cur, pool[data_key], op)
    return zscore_cs(cur)


def train_dual_logit_generator(factor_pool, ret_next, episodes, max_depth, min_depth,
                               top_k, seed, lr, temperature, baseline_beta,
                               train_fraction=0.6, validation_fraction=0.2,
                               archive_size=100, min_cs=10):
    """Train on initial segment; select unique formulas on validation; test once."""
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1-train_fraction):
        raise ValueError("Invalid split fractions")
    if not 1 <= min_depth <= max_depth or episodes < 1 or top_k < 1 or archive_size < top_k:
        raise ValueError("Invalid depth, episode or archive settings")
    n = len(ret_next)-1  # last row has no forward return
    a, b = int(n*train_fraction), int(n*(train_fraction+validation_fraction))
    # purge boundary observations whose t+1 label falls in the next segment
    train, val, test = slice(0,a-1), slice(a,b-1), slice(b,n)
    if min(a-1,b-a-1,n-b) < 2:
        raise ValueError("Insufficient observations for three splits")
    pool = {k:v.reindex_like(ret_next) for k,v in factor_pool.items()}
    keys = [k for k,v in pool.items() if _panel_ok(v.iloc[train],0.30)]
    if not keys:
        raise ValueError("No usable training inputs")
    pol = DualLogitPolicy(max_depth,len(keys),OP_DIM,lr,temperature,baseline_beta,seed)
    train_pool = {k:pool[k].iloc[train] for k in keys}
    archive = {}
    for ep in range(episodes):
        traj, steps = [], []
        depth = int(pol.rng.integers(min_depth,max_depth+1))
        for d in range(depth):
            action = pol.act(d,allow_binary=d>0)
            traj.append(action)
            steps.append((action['op_id'], keys[action['data_id']] if action['data_id'] is not None else None))
        signature = tuple(steps)
        f = evaluate_expression(train_pool, signature)
        valid = _panel_ok(f,0.30)
        reward = _reward_rank_ic(f,ret_next.iloc[train],min_cs) if valid else float("nan")
        pol.update(traj,reward if np.isfinite(reward) else -1.0)
        if valid and np.isfinite(reward):
            archive[signature] = reward
            if len(archive)>archive_size:
                del archive[min(archive,key=archive.get)]
    ranked=[]
    for steps, reward in archive.items():
        f = evaluate_expression(pool,steps)
        if _panel_ok(f.iloc[val],0.30):
            score = _reward_rank_ic(f.iloc[val],ret_next.iloc[val],min_cs)
            if np.isfinite(score):
                ranked.append((score,reward,steps))
    ranked.sort(key=lambda x:(x[0],x[1]),reverse=True)
    out, meta = {}, []
    for i,(score,reward,steps) in enumerate(ranked[:top_k],1):
        f = evaluate_expression(pool,steps)
        name = f"generated_{i:03d}"
        out[name]=f
        test_score = _reward_rank_ic(f.iloc[test],ret_next.iloc[test],min_cs)
        meta.append(dict(name=name,train_ic=reward,validation_ic=score,
                         test_ic=float(test_score) if np.isfinite(test_score) else None,
                         steps=[dict(operator=OP_ACTIONS[o]['name'],data=k) for o,k in steps]))
    return out,meta


def run_generation(xlsx_path, out_dir, **overrides):
    cfg = {**CFG,**overrides}
    os.makedirs(out_dir,exist_ok=True)
    open_, high_, low_, close_, vol_, rets_ = load_and_set_data_from_excel(xlsx_path,use_clean_cache=False)
    screening.set_data(dict(open=open_,high=high_,low=low_,close=close_,volume=vol_))
    ret_next = rets_.shift(-1)
    pool = dict(OPEN=open_,HIGH=high_,LOW=low_,CLOSE=close_,VOLUME=vol_,RET=rets_,VWAP=VWAP,AMOUNT=AMOUNT)
    if cfg['include_alphas']:
        alphas = compute_all_available_alphas(cfg['alpha_max_i'], int((len(close_)-1)*0.6)-1)
        pool.update(list(alphas.items())[:cfg['max_alpha_keep']])
    factors,meta=train_dual_logit_generator(pool,ret_next,**{k:cfg[k] for k in ('episodes','max_depth','min_depth','top_k','seed','lr','temperature','baseline_beta')})
    with open(os.path.join(out_dir,'metadata.json'),'w',encoding='utf-8') as f:
        json.dump(dict(config=cfg,n_pool=len(pool),pool_keys=list(pool),top=meta,split='60/20/20; boundary purge; t+1 close return'),f,indent=2)
    pd.DataFrame(meta).to_csv(os.path.join(out_dir,'candidate_scores.csv'),index=False)
    if factors:
        frames=[]
        for name,df in factors.items():
            frame=df.rename_axis(index='date',columns='asset').stack(future_stack=True).rename('value').reset_index()
            frame['factor']=name; frames.append(frame)
        pd.concat(frames,ignore_index=True).to_csv(os.path.join(out_dir,'generated_factors_long.csv.gz'),index=False,compression='gzip')
        factors[meta[0]['name']].to_csv(os.path.join(out_dir,'top1_factor.csv'))
    return meta
