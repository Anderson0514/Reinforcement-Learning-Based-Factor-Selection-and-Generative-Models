"""Original Alpha catalog, PAC-PPO-style factor screening and ranking."""
# =========================
# Cell 1 (Replace All): ops + global data + CLEANING + CACHE
# =========================
import os
import json
import numpy as np
import pandas as pd

EPS = 1e-12

# ---------------------------------------------------------
# 0) 安全運算（修正 IF：支援 scalar / DataFrame 混用）
# ---------------------------------------------------------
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
    if isinstance(b, (pd.Series, pd.DataFrame)):
        bb = b.replace(0, np.nan)
        return a / bb
    return a / (b if b != 0 else np.nan)

def LOG(x, eps: float = EPS):
    if isinstance(x, (pd.Series, pd.DataFrame)):
        return np.log(x.clip(lower=eps))
    return np.log(max(float(x), eps))

def ABS(x): return np.abs(x)
def SIGN(x): return np.sign(x)
def MAX(A, B): return np.maximum(A, B)
def MIN(A, B): return np.minimum(A, B)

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
# 8) 產業中性化（可留著，不一定用得到）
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

# ---------------------------------------------------------
# 12) Data cleaning + 欄名對齊 + Cache
# ---------------------------------------------------------
CLEAN_CACHE_NPZ = "cleaned_ohlcv_from_excel_cache.npz"

def _clean_col_name(s: str) -> str:
    """把 'TAIWAN ... - PRICE HIGH' 這種統一成 base 名稱 'TAIWAN ...'"""
    s = "" if s is None else str(s)
    s = s.strip()
    s = s.lstrip("'").strip()          # 處理你給的 "'XXXX"
    if " - " in s:
        s = s.split(" - ", 1)[0].strip()
    return s

def _read_df_sheet_and_normalize_cols(path: str, sheet: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet, index_col=0)
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df.loc[df.index.notna()].sort_index()
    if df.index.has_duplicates:
        raise ValueError(f"Duplicate dates in {sheet}")
    df.columns = [ _clean_col_name(c) for c in df.columns ]
    df = df.apply(pd.to_numeric, errors="coerce").astype(float)

    # 若 normalize 後出現重複欄名：用平均合併（比亂掉好）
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
            "note": "returns computed from CLOSE pct_change, NOT from RETURN sheet",
        }, ensure_ascii=False)], dtype=object),
    )

def _load_clean_cache(npz_path: str):
    d = np.load(npz_path, allow_pickle=True)
    dates = pd.to_datetime(d["dates"])
    assets = list(d["assets"].tolist())
    idx = pd.DatetimeIndex(dates)
    cols = pd.Index(assets, dtype=str)

    def mk(name):
        return pd.DataFrame(d[name], index=idx, columns=cols)

    open_  = mk("open")
    high_  = mk("high")
    low_   = mk("low")
    close_ = mk("close")
    vol_   = mk("volume")
    rets_  = mk("returns")

    return open_, high_, low_, close_, vol_, rets_, list(idx), list(cols)

def load_and_set_data_from_excel(
    xlsx_path: str,
    sheet_open="OPEN",
    sheet_high="HIGH",
    sheet_low="LOW",
    sheet_close="CLOSE",
    sheet_volume="VOLUME",
    # ✅ 不再使用 sheet_return（因為你的 RETURN 是 TOT RETURN IND）
    drop_allna_assets: bool = False,
    min_valid_ratio_price: float = 0.30,
    ffill_ohlc: bool = False,
    ffill_limit: int = 5,
    use_clean_cache: bool = False,
    force_rebuild_clean: bool = False,
):
    # 1) 若有 clean cache 就直接讀，避免每次重跑 data cleaning
    if use_clean_cache and (not force_rebuild_clean) and os.path.exists(CLEAN_CACHE_NPZ):
        open_, high_, low_, close_, vol_, rets_, dates, assets = _load_clean_cache(CLEAN_CACHE_NPZ)
        set_data({"open": open_, "high": high_, "low": low_, "close": close_, "volume": vol_})
        return rets_, dates, assets

    # 2) 讀取 + normalize 欄名（把尾巴砍掉對齊 CLOSE）
    open_  = _read_df_sheet_and_normalize_cols(xlsx_path, sheet_open)
    high_  = _read_df_sheet_and_normalize_cols(xlsx_path, sheet_high)
    low_   = _read_df_sheet_and_normalize_cols(xlsx_path, sheet_low)
    close_ = _read_df_sheet_and_normalize_cols(xlsx_path, sheet_close)
    vol_   = _read_df_sheet_and_normalize_cols(xlsx_path, sheet_volume)

    # 3) 對齊共同日期 & 共同資產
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

    # 4) 丟掉「整檔都沒資料」或「有效比例太低」的公司（避免整列 zscore 變 0）
    if drop_allna_assets:
        valid_ratio = close_.iloc[:max(1, int((len(close_)-1)*0.6))].notna().mean(axis=0)
        keep = valid_ratio >= float(min_valid_ratio_price)
        open_  = open_.loc[:, keep]
        high_  = high_.loc[:, keep]
        low_   = low_.loc[:, keep]
        close_ = close_.loc[:, keep]
        vol_   = vol_.loc[:, keep]

    # 5) 缺值處理：偶爾缺值 -> 用前值補（但限制最多補 ffill_limit 天）
    if ffill_ohlc:
        open_  = open_.ffill(limit=ffill_limit)
        high_  = high_.ffill(limit=ffill_limit)
        low_   = low_.ffill(limit=ffill_limit)
        close_ = close_.ffill(limit=ffill_limit)
        vol_   = vol_.ffill(limit=ffill_limit)

    # 6) returns 全改用 close 計算（✅ 這是你要求的）
    rets_ = close_.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)

    # 7) 註冊到 alpha 全域資料
    set_data({"open": open_, "high": high_, "low": low_, "close": close_, "volume": vol_})

    # 8) 存 clean cache：之後不用再重跑 cleaning
    if use_clean_cache:
        _save_clean_cache(CLEAN_CACHE_NPZ, open_, high_, low_, close_, vol_, rets_)

    return rets_, list(close_.index), list(close_.columns)

# ---------------------------------------------------------
# 13) 橫斷面 z-score
# ---------------------------------------------------------
def zscore_cs(df: pd.DataFrame) -> pd.DataFrame:
    def z(row: pd.Series):
        valid = row.dropna()
        if valid.size < 2:
            return row * 0.0
        m = valid.mean()
        s = valid.std(ddof=0)
        if s == 0 or np.isnan(s):
            return row * 0.0
        return ((row - m) / s).fillna(0.0)
    return df.apply(z, axis=1)


# =========================================================
# Cell 2) alphas_001_292 (in-notebook version)
#   - 不讀檔、不處理資料：只定義 alpha 與 compute 介面
#   - 依賴 Cell 1 先 load_and_set_data_from_excel() / set_data()
# =========================================================
import numpy as np
import pandas as pd

# ---------------------------------------------------------
# 小工具（只做保底）
# ---------------------------------------------------------
_EPS = 1e-12

def _nan_like(x):
    if isinstance(x, (pd.DataFrame, pd.Series)):
        return x * np.nan
    return np.nan

def _get(name: str):
    # 在同一本 notebook：直接讀全域變數
    return globals().get(name, None)

def _need(name: str):
    x = _get(name)
    if x is None:
        raise NameError(f"[alpha] 缺少必要變數：{name}（請在 Cell 1 先 set_data / load_and_set_data_from_excel）")
    return x

# 這個在 alpha_030 會用到：若 Cell1 沒定義就提供可跑版本（rolling OLS）
if "REGRESI_MULTI" not in globals():
    def REGRESI_MULTI(y: pd.DataFrame, xs: list[pd.DataFrame], d: int):
        d = int(d)
        if y is None or any(x is None for x in xs):
            return _nan_like(y)

        cols = y.columns
        idx = y.index
        out = pd.DataFrame(np.nan, index=idx, columns=cols, dtype=float)

        Xs = [x.astype(float) for x in xs]
        Y = y.astype(float)

        for c in cols:
            yc = Y[c]
            Xc = pd.concat([x[c] for x in Xs], axis=1)
            Xc.columns = [f"x{i+1}" for i in range(Xc.shape[1])]

            for t in range(d - 1, len(idx)):
                ywin = yc.iloc[t - d + 1: t + 1]
                Xwin = Xc.iloc[t - d + 1: t + 1]

                df = pd.concat([ywin, Xwin], axis=1).dropna()
                if df.shape[0] < d:
                    continue

                yw = df.iloc[:, 0].values
                Xw = df.iloc[:, 1:].values
                Xw = np.column_stack([np.ones(len(yw)), Xw])

                try:
                    beta = np.linalg.lstsq(Xw, yw, rcond=None)[0]
                    yhat = Xw[-1, :] @ beta
                    out.iloc[t, out.columns.get_loc(c)] = yw[-1] - yhat
                except Exception:
                    out.iloc[t, out.columns.get_loc(c)] = np.nan

        return out

# =========================================================
# Alpha 001 ~ 191（GTJA Alpha191）
# =========================================================

def alpha_001():
    return (-1 * CORR(RANK(DELTA(LOG(VOLUME), 1)), RANK(SAFE_DIV((CLOSE - OPEN), OPEN)), 6))

def alpha_002():
    return (-1 * DELTA(SAFE_DIV(((CLOSE - LOW) - (HIGH - CLOSE)), (HIGH - LOW)), 1))

def alpha_003():
    c1 = DELAY(CLOSE, 1)
    term = IF(CLOSE == c1, 0, CLOSE - IF(CLOSE > c1, MIN(LOW, c1), MAX(HIGH, c1)))
    return SUM(term, 6)

def alpha_004():
    a = (SUM(CLOSE, 8) / 8) + STD(CLOSE, 8)
    b = (SUM(CLOSE, 2) / 2)
    c = (SUM(CLOSE, 8) / 8) - STD(CLOSE, 8)
    vr = SAFE_DIV(VOLUME, MEAN(VOLUME, 20))
    return IF(a < b, -1, IF(b < c, 1, IF((vr >= 1), 1, -1)))

def alpha_005():
    return (-1 * TSMAX(CORR(TSRANK(VOLUME, 5), TSRANK(HIGH, 5), 5), 3))

def alpha_006():
    return (RANK(SIGN(DELTA(((OPEN * 0.85) + (HIGH * 0.15)), 4))) * -1)

def alpha_007():
    x = (VWAP - CLOSE)
    return ((RANK(TSMAX(x, 3)) + RANK(TSMIN(x, 3))) * RANK(DELTA(VOLUME, 3)))

def alpha_008():
    return RANK(DELTA(((((HIGH + LOW) / 2) * 0.2) + (VWAP * 0.8)), 4) * -1)

def alpha_009():
    mid = (HIGH + LOW) / 2
    mid_lag = (DELAY(HIGH, 1) + DELAY(LOW, 1)) / 2
    return SMA(SAFE_DIV((mid - mid_lag) * (HIGH - LOW), VOLUME), 7, 2)

def alpha_010():
    x = IF(RET < 0, STD(RET, 20), CLOSE)
    return RANK(TSMAX(SIGNEDPOWER(x, 2.0), 5))

def alpha_011():
    return SUM(SAFE_DIV(((CLOSE - LOW) - (HIGH - CLOSE)), (HIGH - LOW)) * VOLUME, 6)

def alpha_012():
    return (RANK((OPEN - (SUM(VWAP, 10) / 10))) * (-1 * (RANK(ABS((CLOSE - VWAP))))))

def alpha_013():
    return (((HIGH * LOW) ** 0.5) - VWAP)

def alpha_014():
    return (CLOSE - DELAY(CLOSE, 5))

def alpha_015():
    return (SAFE_DIV(OPEN, DELAY(CLOSE, 1)) - 1)

def alpha_016():
    return (-1 * TSMAX(RANK(CORR(RANK(VOLUME), RANK(VWAP), 5)), 5))

def alpha_017():
    return (RANK((VWAP - TSMAX(VWAP, 15))) ** DELTA(CLOSE, 5))

def alpha_018():
    return SAFE_DIV(CLOSE, DELAY(CLOSE, 5))

def alpha_019():
    c5 = DELAY(CLOSE, 5)
    return IF(CLOSE < c5, SAFE_DIV((CLOSE - c5), c5),
              IF(CLOSE == c5, 0, SAFE_DIV((CLOSE - c5), CLOSE)))

def alpha_020():
    return SAFE_DIV((CLOSE - DELAY(CLOSE, 6)), DELAY(CLOSE, 6)) * 100

def alpha_021():
    return REGBETA_TIME(MEAN(CLOSE, 6), 6)

def alpha_022():
    x = SAFE_DIV((CLOSE - MEAN(CLOSE, 6)), MEAN(CLOSE, 6))
    return SMA((x - DELAY(x, 3)), 12, 1)

def alpha_023():
    std20 = STD(CLOSE, 20)
    up = IF(CLOSE > DELAY(CLOSE, 1), std20, 0)
    down = IF(CLOSE <= DELAY(CLOSE, 1), std20, 0)
    num = SMA(up, 20, 1)
    den = num + SMA(down, 20, 1)
    return SAFE_DIV(num, den) * 100

def alpha_024():
    return SMA(CLOSE - DELAY(CLOSE, 5), 5, 1)

def alpha_025():
    x = DELTA(CLOSE, 7) * (1 - RANK(DECAYLINEAR(SAFE_DIV(VOLUME, MEAN(VOLUME, 20)), 9)))
    return ((-1 * RANK(x)) * (1 + RANK(SUM(RET, 250))))

def alpha_026():
    return (((SUM(CLOSE, 7) / 7) - CLOSE) + (CORR(VWAP, DELAY(CLOSE, 5), 230)))

def alpha_027():
    r3 = SAFE_DIV((CLOSE - DELAY(CLOSE, 3)), DELAY(CLOSE, 3)) * 100
    r6 = SAFE_DIV((CLOSE - DELAY(CLOSE, 6)), DELAY(CLOSE, 6)) * 100
    return WMA(r3 + r6, 12)

def alpha_028():
    stoch = SAFE_DIV((CLOSE - TSMIN(LOW, 9)), (TSMAX(HIGH, 9) - TSMIN(LOW, 9))) * 100
    a = SMA(stoch, 3, 1)
    b = SMA(a, 3, 1)
    return 3 * a - 2 * b

def alpha_029():
    return SAFE_DIV((CLOSE - DELAY(CLOSE, 6)), DELAY(CLOSE, 6)) * VOLUME

def alpha_030():
    y = (SAFE_DIV(CLOSE, DELAY(CLOSE, 1)) - 1)
    if _get("MKT") is None or _get("SMB") is None or _get("HML") is None:
        return _nan_like(CLOSE)
    resid = REGRESI_MULTI(y, [MKT, SMB, HML], 60)
    return WMA((resid ** 2), 20)

def alpha_031():
    return SAFE_DIV((CLOSE - MEAN(CLOSE, 12)), MEAN(CLOSE, 12)) * 100

def alpha_032():
    return (-1 * SUM(RANK(CORR(RANK(HIGH), RANK(VOLUME), 3)), 3))

def alpha_033():
    x = (-1 * TSMIN(LOW, 5)) + DELAY(TSMIN(LOW, 5), 5)
    y = RANK(SAFE_DIV((SUM(RET, 240) - SUM(RET, 20)), 220))
    return (x * y * TSRANK(VOLUME, 5))

def alpha_034():
    return SAFE_DIV(MEAN(CLOSE, 12), CLOSE)

def alpha_035():
    a = RANK(DECAYLINEAR(DELTA(OPEN, 1), 15))
    b = RANK(DECAYLINEAR(CORR(VOLUME, OPEN, 17), 7))
    return (MIN(a, b) * -1)

def alpha_036():
    return RANK(SUM(CORR(RANK(VOLUME), RANK(VWAP), 6), 2))

def alpha_037():
    x = (SUM(OPEN, 5) * SUM(RET, 5))
    return (-1 * RANK(x - DELAY(x, 10)))

def alpha_038():
    return IF((SUM(HIGH, 20) / 20) < HIGH, (-1 * DELTA(HIGH, 2)), 0)

def alpha_039():
    a = RANK(DECAYLINEAR(DELTA(CLOSE, 2), 8))
    b = RANK(DECAYLINEAR(CORR(((VWAP * 0.3) + (OPEN * 0.7)), SUM(MEAN(VOLUME, 180), 37), 14), 12))
    return ((a - b) * -1)

def alpha_040():
    up = IF(CLOSE > DELAY(CLOSE, 1), VOLUME, 0)
    dn = IF(CLOSE <= DELAY(CLOSE, 1), VOLUME, 0)
    return SAFE_DIV(SUM(up, 26), SUM(dn, 26)) * 100

def alpha_041():
    return (RANK(TSMAX(DELTA(VWAP, 3), 5)) * -1)

def alpha_042():
    return ((-1 * RANK(STD(HIGH, 10))) * CORR(HIGH, VOLUME, 10))

def alpha_043():
    dv = IF(CLOSE > DELAY(CLOSE, 1), VOLUME, IF(CLOSE < DELAY(CLOSE, 1), -VOLUME, 0))
    return SUM(dv, 6)

def alpha_044():
    a = TSRANK(DECAYLINEAR(CORR(LOW, MEAN(VOLUME, 10), 7), 6), 4)
    b = TSRANK(DECAYLINEAR(DELTA(VWAP, 3), 10), 15)
    return (a + b)

def alpha_045():
    return (RANK(DELTA(((CLOSE * 0.6) + (OPEN * 0.4)), 1)) * RANK(CORR(VWAP, MEAN(VOLUME, 150), 15)))

def alpha_046():
    return (MEAN(CLOSE, 3) + MEAN(CLOSE, 6) + MEAN(CLOSE, 12) + MEAN(CLOSE, 24)) / (4 * CLOSE)

def alpha_047():
    x = SAFE_DIV((TSMAX(HIGH, 6) - CLOSE), (TSMAX(HIGH, 6) - TSMIN(LOW, 6))) * 100
    return SMA(x, 9, 1)

def alpha_048():
    s = SIGN(CLOSE - DELAY(CLOSE, 1)) + SIGN(DELAY(CLOSE, 1) - DELAY(CLOSE, 2)) + SIGN(DELAY(CLOSE, 2) - DELAY(CLOSE, 3))
    return (-1 * SAFE_DIV((RANK(s) * SUM(VOLUME, 5)), SUM(VOLUME, 20)))

def alpha_049():
    a = IF((HIGH + LOW) >= (DELAY(HIGH, 1) + DELAY(LOW, 1)), 0,
           MAX(ABS(HIGH - DELAY(HIGH, 1)), ABS(LOW - DELAY(LOW, 1))))
    b = IF((HIGH + LOW) <= (DELAY(HIGH, 1) + DELAY(LOW, 1)), 0,
           MAX(ABS(HIGH - DELAY(HIGH, 1)), ABS(LOW - DELAY(LOW, 1))))
    sa = SUM(a, 12)
    sb = SUM(b, 12)
    return SAFE_DIV(sa, (sa + sb))

def alpha_050():
    a = IF((HIGH + LOW) <= (DELAY(HIGH, 1) + DELAY(LOW, 1)), 0,
           MAX(ABS(HIGH - DELAY(HIGH, 1)), ABS(LOW - DELAY(LOW, 1))))
    b = IF((HIGH + LOW) >= (DELAY(HIGH, 1) + DELAY(LOW, 1)), 0,
           MAX(ABS(HIGH - DELAY(HIGH, 1)), ABS(LOW - DELAY(LOW, 1))))
    sa = SUM(a, 12)
    sb = SUM(b, 12)
    part1 = SAFE_DIV(sa, (sa + sb))
    part2 = SAFE_DIV(sb, (sb + sa))
    return (part1 - part2)

def alpha_051():
    a = IF((HIGH + LOW) >= (DELAY(HIGH, 1) + DELAY(LOW, 1)), 0,
           MAX(ABS(HIGH - DELAY(HIGH, 1)), ABS(LOW - DELAY(LOW, 1))))
    b = IF((HIGH + LOW) <= (DELAY(HIGH, 1) + DELAY(LOW, 1)), 0,
           MAX(ABS(HIGH - DELAY(HIGH, 1)), ABS(LOW - DELAY(LOW, 1))))
    sa = SUM(a, 12)
    sb = SUM(b, 12)
    return SAFE_DIV(sa, (sa + sb))

def alpha_052():
    tp = (HIGH + LOW + CLOSE) / 3
    up = MAX(0, HIGH - DELAY(tp, 1))
    dn = MAX(0, DELAY(tp, 1) - LOW)
    return SAFE_DIV(SUM(up, 26), SUM(dn, 26)) * 100

def alpha_053():
    return COUNT(CLOSE > DELAY(CLOSE, 1), 12) / 12 * 100

def alpha_054():
    return (-1 * RANK((STD(ABS(CLOSE - OPEN), 10) + (CLOSE - OPEN)) + CORR(CLOSE, OPEN, 10)))

def alpha_055():
    return _nan_like(CLOSE)

def alpha_056():
    return _nan_like(CLOSE)

def alpha_057():
    stoch = SAFE_DIV((CLOSE - TSMIN(LOW, 9)), (TSMAX(HIGH, 9) - TSMIN(LOW, 9))) * 100
    return SMA(stoch, 3, 1)

def alpha_058():
    return COUNT(CLOSE > DELAY(CLOSE, 1), 20) / 20 * 100

def alpha_059():
    c1 = DELAY(CLOSE, 1)
    term = IF(CLOSE == c1, 0, CLOSE - IF(CLOSE > c1, MIN(LOW, c1), MAX(HIGH, c1)))
    return SUM(term, 20)

def alpha_060():
    return SUM(SAFE_DIV(((CLOSE - LOW) - (HIGH - CLOSE)), (HIGH - LOW)) * VOLUME, 20)

def alpha_061():
    a = RANK(DECAYLINEAR(DELTA(VWAP, 1), 12))
    b = RANK(DECAYLINEAR(RANK(CORR(LOW, MEAN(VOLUME, 80), 8)), 17))
    return (-1 * MAX(a, b))

def alpha_062():
    return (-1 * CORR(HIGH, RANK(VOLUME), 5))

def alpha_063():
    num = SMA(MAX(CLOSE - DELAY(CLOSE, 1), 0), 6, 1)
    den = SMA(ABS(CLOSE - DELAY(CLOSE, 1)), 6, 1)
    return SAFE_DIV(num, den) * 100

def alpha_064():
    a = RANK(DECAYLINEAR(CORR(RANK(VWAP), RANK(VOLUME), 4), 4))
    b = RANK(DECAYLINEAR(TSMAX(CORR(RANK(CLOSE), RANK(MEAN(VOLUME, 60)), 4), 13), 14))
    return (-1 * MAX(a, b))

def alpha_065():
    return SAFE_DIV(MEAN(CLOSE, 6), CLOSE)

def alpha_066():
    return SAFE_DIV((CLOSE - MEAN(CLOSE, 6)), MEAN(CLOSE, 6)) * 100

def alpha_067():
    num = SMA(MAX(CLOSE - DELAY(CLOSE, 1), 0), 24, 1)
    den = SMA(ABS(CLOSE - DELAY(CLOSE, 1)), 24, 1)
    return SAFE_DIV(num, den) * 100

def alpha_068():
    mid = (HIGH + LOW) / 2
    mid_lag = (DELAY(HIGH, 1) + DELAY(LOW, 1)) / 2
    return SMA(SAFE_DIV((mid - mid_lag) * (HIGH - LOW), VOLUME), 15, 2)

def alpha_069():
    if _get("DTM") is None or _get("DBM") is None:
        return _nan_like(CLOSE)
    return IF(SUM(DTM, 20) > SUM(DBM, 20),
              SAFE_DIV(SUM(DTM, 20) - SUM(DBM, 20), SUM(DTM, 20)),
              IF(SUM(DTM, 20) == SUM(DBM, 20), 0,
                 SAFE_DIV(SUM(DTM, 20) - SUM(DBM, 20), SUM(DBM, 20))))

def alpha_070():
    return STD(AMOUNT, 6)

def alpha_071():
    return SAFE_DIV((CLOSE - MEAN(CLOSE, 24)), MEAN(CLOSE, 24)) * 100

def alpha_072():
    x = SAFE_DIV((TSMAX(HIGH, 6) - CLOSE), (TSMAX(HIGH, 6) - TSMIN(LOW, 6))) * 100
    return SMA(x, 15, 1)

def alpha_073():
    a = TSRANK(DECAYLINEAR(DECAYLINEAR(CORR(CLOSE, VOLUME, 10), 16), 4), 5)
    b = RANK(DECAYLINEAR(CORR(VWAP, MEAN(VOLUME, 30), 4), 3))
    return (-1 * (a - b))

def alpha_074():
    a = RANK(CORR(SUM(((LOW * 0.35) + (VWAP * 0.65)), 20), SUM(MEAN(VOLUME, 40), 20), 7))
    b = RANK(CORR(RANK(VWAP), RANK(VOLUME), 6))
    return (a + b)

def alpha_075():
    if _get("BENCH_OPEN") is None or _get("BENCH_CLOSE") is None:
        return _nan_like(CLOSE)
    num = COUNT((CLOSE > OPEN) & (BENCH_CLOSE < BENCH_OPEN), 50)
    den = COUNT((BENCH_CLOSE < BENCH_OPEN), 50)
    return SAFE_DIV(num, den)

def alpha_076():
    x = SAFE_DIV(ABS((SAFE_DIV(CLOSE, DELAY(CLOSE, 1)) - 1)), VOLUME)
    return SAFE_DIV(STD(x, 20), MEAN(x, 20))

def alpha_077():
    a = RANK(DECAYLINEAR((((HIGH + LOW) / 2) + HIGH) - (VWAP + HIGH), 20))
    b = RANK(DECAYLINEAR(CORR(((HIGH + LOW) / 2), MEAN(VOLUME, 40), 3), 6))
    return MIN(a, b)

def alpha_078():
    tp = (HIGH + LOW + CLOSE) / 3
    ma = MEAN(tp, 12)
    den = 0.015 * MEAN(ABS(CLOSE - MEAN(tp, 12)), 12)
    return SAFE_DIV((tp - ma), den)

def alpha_079():
    num = SMA(MAX(CLOSE - DELAY(CLOSE, 1), 0), 12, 1)
    den = SMA(ABS(CLOSE - DELAY(CLOSE, 1)), 12, 1)
    return SAFE_DIV(num, den) * 100

def alpha_080():
    return SAFE_DIV((VOLUME - DELAY(VOLUME, 5)), DELAY(VOLUME, 5)) * 100

def alpha_081():
    return SMA(VOLUME, 21, 2)

def alpha_082():
    x = SAFE_DIV((TSMAX(HIGH, 6) - CLOSE), (TSMAX(HIGH, 6) - TSMIN(LOW, 6))) * 100
    return SMA(x, 20, 1)

def alpha_083():
    return (-1 * RANK(COV(RANK(HIGH), RANK(VOLUME), 5)))

def alpha_084():
    dv = IF(CLOSE > DELAY(CLOSE, 1), VOLUME, IF(CLOSE < DELAY(CLOSE, 1), -VOLUME, 0))
    return SUM(dv, 20)

def alpha_085():
    return (TSRANK(SAFE_DIV(VOLUME, MEAN(VOLUME, 20)), 20) * TSRANK((-1 * DELTA(CLOSE, 7)), 8))

def alpha_086():
    a = SAFE_DIV((DELAY(CLOSE, 20) - DELAY(CLOSE, 10)), 10)
    b = SAFE_DIV((DELAY(CLOSE, 10) - CLOSE), 10)
    s = a - b
    return IF(0.25 < s, -1, IF(s < 0, 1, (-1) * (CLOSE - DELAY(CLOSE, 1))))

def alpha_087():
    a = RANK(DECAYLINEAR(DELTA(VWAP, 4), 7))
    b = TSRANK(DECAYLINEAR(SAFE_DIV((LOW - VWAP), (OPEN - ((HIGH + LOW) / 2))), 11), 7)
    return (-1 * (a + b))

def alpha_088():
    return SAFE_DIV((CLOSE - DELAY(CLOSE, 20)), DELAY(CLOSE, 20)) * 100

def alpha_089():
    a = SMA(CLOSE, 13, 2)
    b = SMA(CLOSE, 27, 2)
    return 2 * (a - b - SMA((a - b), 10, 2))

def alpha_090():
    return (RANK(CORR(RANK(VWAP), RANK(VOLUME), 5)) * -1)

def alpha_091():
    return ((RANK((CLOSE - TSMAX(CLOSE, 5))) * RANK(CORR(MEAN(VOLUME, 40), LOW, 5))) * -1)

def alpha_092():
    a = RANK(DECAYLINEAR(DELTA(((CLOSE * 0.35) + (VWAP * 0.65)), 2), 3))
    b = TSRANK(DECAYLINEAR(ABS(CORR(MEAN(VOLUME, 180), CLOSE, 13)), 5), 15)
    return (-1 * MAX(a, b))

def alpha_093():
    return SUM(IF(OPEN >= DELAY(OPEN, 1), 0, MAX((OPEN - LOW), (OPEN - DELAY(OPEN, 1)))), 20)

def alpha_094():
    dv = IF(CLOSE > DELAY(CLOSE, 1), VOLUME, IF(CLOSE < DELAY(CLOSE, 1), -VOLUME, 0))
    return SUM(dv, 30)

def alpha_095():
    return STD(AMOUNT, 20)

def alpha_096():
    stoch = SAFE_DIV((CLOSE - TSMIN(LOW, 9)), (TSMAX(HIGH, 9) - TSMIN(LOW, 9))) * 100
    return SMA(SMA(stoch, 3, 1), 3, 1)

def alpha_097():
    return STD(VOLUME, 10)

def alpha_098():
    cond = SAFE_DIV(DELTA((SUM(CLOSE, 100) / 100), 100), DELAY(CLOSE, 100)) <= 0.05
    return IF(cond, (-1 * (CLOSE - TSMIN(CLOSE, 100))), (-1 * DELTA(CLOSE, 3)))

def alpha_099():
    return (-1 * RANK(COV(RANK(CLOSE), RANK(VOLUME), 5)))

def alpha_100():
    return STD(VOLUME, 20)

def alpha_101():
    a = RANK(CORR(CLOSE, SUM(MEAN(VOLUME, 30), 37), 15))
    b = RANK(CORR(RANK(((HIGH * 0.1) + (VWAP * 0.9))), RANK(VOLUME), 11))
    return IF(a < b, -1, 0)

# 你特別要求的穩定 alpha_143
def alpha_143():
    def _rec_series(s: pd.Series) -> pd.Series:
        out = pd.Series(np.nan, index=s.index, dtype=float)
        prev = np.nan
        vals = s.values.astype(float)
        for i in range(len(vals)):
            if i == 0:
                prev = 1.0 if np.isfinite(vals[i]) else np.nan
                out.iloc[i] = prev
                continue
            if not (np.isfinite(vals[i]) and np.isfinite(vals[i - 1])) or vals[i - 1] == 0:
                out.iloc[i] = prev
                continue
            r = vals[i] / vals[i - 1] - 1.0
            if not np.isfinite(prev):
                prev = 1.0
            if np.isfinite(r) and r > 0:
                prev = prev * r
            out.iloc[i] = prev
        return out
    return CLOSE.apply(_rec_series, axis=0) if isinstance(CLOSE, pd.DataFrame) else _rec_series(CLOSE)

# 102~191 placeholder（與你原本一致）
def _placeholder_alpha_191(i: int):
    def _f():
        return _nan_like(CLOSE)
    _f.__name__ = f"alpha_{i:03d}"
    return _f

for _i in range(102, 192):
    nm = f"alpha_{_i:03d}"
    if nm not in globals():
        globals()[nm] = _placeholder_alpha_191(_i)

# =========================================================
# Alpha 192 ~ 292（WorldQuant Alpha101 -> Alpha#1~#101）
# =========================================================

def alpha_192():  # Alpha#1
    x = IF(RET < 0, STD(RET, 20), CLOSE)
    return (RANK(HIGHDAY(SIGNEDPOWER(x, 2.0), 5)) - 0.5)

def alpha_193():  # Alpha#2
    return (-1 * CORR(RANK(DELTA(LOG(VOLUME), 2)), RANK(SAFE_DIV((CLOSE - OPEN), OPEN)), 6))

def alpha_194():  # Alpha#3
    return (-1 * CORR(RANK(OPEN), RANK(VOLUME), 10))

def alpha_195():  # Alpha#4
    return (-1 * TSRANK(RANK(LOW), 9))

def alpha_196():  # Alpha#5
    return (RANK(OPEN - (SUM(VWAP, 10) / 10.0)) * (-1 * ABS(RANK(CLOSE - VWAP))))

def alpha_197():  # Alpha#6
    return (-1 * CORR(OPEN, VOLUME, 10))

def alpha_198():  # Alpha#7
    return IF(ADV20 < VOLUME,
              ((-1 * TSRANK(ABS(DELTA(CLOSE, 7)), 60)) * SIGN(DELTA(CLOSE, 7))),
              (-1 * 1.0))

def alpha_199():  # Alpha#8
    x = (SUM(OPEN, 5) * SUM(RET, 5))
    return (-1 * RANK(x - DELAY(x, 10)))

def alpha_200():  # Alpha#9
    dc = DELTA(CLOSE, 1)
    return IF(0 < TSMIN(dc, 5), dc, IF(TSMAX(dc, 5) < 0, dc, (-1 * dc)))

def alpha_201():  # Alpha#10
    dc = DELTA(CLOSE, 1)
    expr = IF(0 < TSMIN(dc, 4), dc, IF(TSMAX(dc, 4) < 0, dc, (-1 * dc)))
    return RANK(expr)

def alpha_202():  # Alpha#11
    return ((RANK(TSMAX(VWAP - CLOSE, 3)) + RANK(TSMIN(VWAP - CLOSE, 3))) * RANK(DELTA(VOLUME, 3)))

def alpha_203():  # Alpha#12
    return (SIGN(DELTA(VOLUME, 1)) * (-1 * DELTA(CLOSE, 1)))

def alpha_204():  # Alpha#13
    return (-1 * RANK(COV(RANK(CLOSE), RANK(VOLUME), 5)))

def alpha_205():  # Alpha#14
    return ((-1 * RANK(DELTA(RET, 3))) * CORR(OPEN, VOLUME, 10))

def alpha_206():  # Alpha#15
    return (-1 * SUM(RANK(CORR(RANK(HIGH), RANK(VOLUME), 3)), 3))

def alpha_207():  # Alpha#16
    return (-1 * RANK(COV(RANK(HIGH), RANK(VOLUME), 5)))

def alpha_208():  # Alpha#17
    return (((-1 * RANK(TSRANK(CLOSE, 10))) *
             RANK(DELTA(DELTA(CLOSE, 1), 1))) *
            RANK(TSRANK(SAFE_DIV(VOLUME, ADV20), 5)))

def alpha_209():  # Alpha#18
    return (-1 * RANK((STD(ABS(CLOSE - OPEN), 5) + (CLOSE - OPEN)) + CORR(CLOSE, OPEN, 10)))

def alpha_210():  # Alpha#19
    return ((-1 * SIGN((CLOSE - DELAY(CLOSE, 7)) + DELTA(CLOSE, 7))) * (1 + RANK(1 + SUM(RET, 250))))

def alpha_211():  # Alpha#20
    return (((-1 * RANK(OPEN - DELAY(HIGH, 1))) *
             RANK(OPEN - DELAY(CLOSE, 1))) *
            RANK(OPEN - DELAY(LOW, 1)))

def alpha_212():  # Alpha#21
    a = (SUM(CLOSE, 8) / 8.0) + STD(CLOSE, 8)
    b = (SUM(CLOSE, 2) / 2.0)
    c = (SUM(CLOSE, 8) / 8.0) - STD(CLOSE, 8)
    vr = SAFE_DIV(VOLUME, ADV20)
    return IF(a < b, -1.0,
              IF(b < c, 1.0,
                 IF((1 < vr) | (vr == 1), 1.0, -1.0)))

def alpha_213():  # Alpha#22
    return (-1 * (DELTA(CORR(HIGH, VOLUME, 5), 5) * RANK(STD(CLOSE, 20))))

def alpha_214():  # Alpha#23
    return IF((SUM(HIGH, 20) / 20.0) < HIGH, (-1 * DELTA(HIGH, 2)), 0.0)

def alpha_215():  # Alpha#24
    cond = (SAFE_DIV(DELTA((SUM(CLOSE, 100) / 100.0), 100), DELAY(CLOSE, 100)) <= 0.05)
    return IF(cond, (-1 * (CLOSE - TSMIN(CLOSE, 100))), (-1 * DELTA(CLOSE, 3)))

def alpha_216():  # Alpha#25
    return RANK((((-1 * RET) * ADV20) * VWAP) * (HIGH - CLOSE))

def alpha_217():  # Alpha#26
    return (-1 * TSMAX(CORR(TSRANK(VOLUME, 5), TSRANK(HIGH, 5), 5), 3))

def alpha_218():  # Alpha#27
    x = (SUM(CORR(RANK(VOLUME), RANK(VWAP), 6), 2) / 2.0)
    return IF(0.5 < RANK(x), (-1.0), 1.0)

def alpha_219():  # Alpha#28
    return SCALE((CORR(ADV20, LOW, 5) + ((HIGH + LOW) / 2.0)) - CLOSE)

def alpha_220():  # Alpha#29
    return _nan_like(CLOSE)

def alpha_221():  # Alpha#30
    s = (SIGN(CLOSE - DELAY(CLOSE, 1)) +
         SIGN(DELAY(CLOSE, 1) - DELAY(CLOSE, 2)) +
         SIGN(DELAY(CLOSE, 2) - DELAY(CLOSE, 3)))
    return SAFE_DIV(((1.0 - RANK(s)) * SUM(VOLUME, 5)), SUM(VOLUME, 20))

# 222~291 placeholder（與你原本一致）
def _placeholder_alpha_101(i: int):
    def _f():
        return _nan_like(CLOSE)
    _f.__name__ = f"alpha_{i:03d}"
    return _f

for _i in range(222, 292):
    nm = f"alpha_{_i:03d}"
    if nm not in globals():
        globals()[nm] = _placeholder_alpha_101(_i)

def alpha_292():  # Alpha#101
    return SAFE_DIV((CLOSE - OPEN), ((HIGH - LOW) + 0.001))

# =========================================================
# 註冊 + 計算介面（算到 292）
# =========================================================
_ALPHA_FUNCS = {i: globals()[f"alpha_{i:03d}"] for i in range(1, 293)}

def compute_alpha(i: int):
    return _ALPHA_FUNCS[int(i)]()

def compute_all_alphas(max_i: int = 292):
    max_i = int(max_i)
    out = {}
    for i in range(1, max_i + 1):
        out[f"alpha_{i:03d}"] = _ALPHA_FUNCS[i]()
    return out


# The original catalog reserves these IDs; they are not implemented formulas.
PLACEHOLDER_IDS = frozenset((set(range(102, 192)) - {143}) | set(range(222, 292)) | {55, 56, 220})


# =========================================================
# Cell 3) train_pacppo_cvar (in-notebook version)
#   - 只修正：取消跨檔 import，改用同 notebook 的函數/變數
#   - PAC-PPO + CVaR 計算邏輯完全不改
# =========================================================

import os
import json
import typing as T
from dataclasses import dataclass, field
from math import lgamma

import numpy as np
import pandas as pd

# ✅ 在 notebook：load_and_set_data_from_excel / zscore_cs 已於 Cell1 定義
# ✅ 在 notebook：alpha_001..alpha_292 已於 Cell2 定義

# =========================================================
# 路徑 / 讀檔設定
# =========================================================
TEJ_XLSX_PATH = os.environ.get("FACTOR_DATA_XLSX", "data/ohlcv.xlsx")

RETURN_SHEET_NAME = "RETURN"

FEATURES_NPZ = "alpha_001_292_features_cache.npz"
HELDOUT_TEST_NPZ = "heldout_test_data_pacppo.npz"

CHECKPOINT_JSON = "cppo_pacppo_cvar_checkpoint.json"
TRAIN_LOG_ALL_RUNS = "cppo_pacppo_cvar_training_log_all_runs.csv"
RANK_AGG_FULL_CSV = "factor_importance_dynamic_pac_rank_agg_full.csv"
AGG_IMPORTANCE_CSV = "factor_importance_dynamic_pac.csv"

# =========================================================
# 小工具：returns 前處理（對齊你參考碼口味）
# =========================================================
def _maybe_to_decimal(df: pd.DataFrame, max_abs: float = 2.0) -> pd.DataFrame:
    vals = np.asarray(df.values, dtype=float).ravel()
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return df
    q = np.quantile(np.abs(vals), 0.99)
    return (df / 100.0) if q > max_abs else df

def _prep_returns_like_ref(df_ret: pd.DataFrame) -> pd.DataFrame:
    df_ret = _maybe_to_decimal(df_ret)
    df_ret = df_ret.clip(-0.15, 0.15)
    df_ret = df_ret.fillna(0.0)
    return df_ret

# =========================================================
# 1) alpha registry（嚴格：必須 1..292 都存在）
#   ✅ notebook 版：直接從 globals() 抓 alpha_001..alpha_292
# =========================================================
def build_alpha_registry_strict(alpha_max: int = 292) -> dict[int, T.Callable[[], pd.DataFrame]]:
    funcs: dict[int, T.Callable[[], pd.DataFrame]] = {}
    missing: list[str] = []
    g = globals()
    for i in range(1, alpha_max + 1):
        name = f"alpha_{i:03d}"
        fn = g.get(name, None)
        if callable(fn):
            funcs[i] = fn
        else:
            missing.append(name)
    if missing:
        raise RuntimeError(
            f"[FATAL] Missing alpha functions: {missing[:30]}"
            + ("" if len(missing) <= 30 else f" ... total={len(missing)}")
        )
    return funcs

def compute_all_alphas_strict(alpha_max: int = 292) -> dict[str, pd.DataFrame]:
    reg = build_alpha_registry_strict(alpha_max)
    out: dict[str, pd.DataFrame] = {}
    for i in range(1, alpha_max + 1):
        name = f"alpha_{i:03d}"
        val = reg[i]()
        if not isinstance(val, pd.DataFrame):
            raise TypeError(f"{name} must return DataFrame, got {type(val)}")
        out[name] = val
    return out

# =========================================================
# 2) cache：只建一次（X_used, r_next, factor_names, dates）
# =========================================================
# ✅ Fix: 讓 build_features_cache_npz 吃得下 return_sheet 這個參數（但直接忽略）
# 你只要把這個「完整函數」貼上去覆蓋你目前的 build_features_cache_npz 即可

import os, json
import numpy as np
import pandas as pd

def build_features_cache_npz(
    xlsx_path: str,
    out_npz: str = "alpha_001_292_features_cache.npz",
    alpha_max: int = 292,
    min_coverage: float = 0.30,
    apply_cs_zscore: bool = True,
    force_rebuild: bool = False,
    return_sheet: str | None = None,   # ✅ 加回來：避免 TypeError（但會被忽略）
    **kwargs,                          # ✅ 保險：就算上層多塞參數也不會炸
) -> str:
    # 忽略 return_sheet：因為 returns 已經改成由 CLOSE 計算

    if (not force_rebuild) and os.path.exists(out_npz):
        print(f"[INFO] cache exists -> {out_npz}")
        return out_npz

    # ✅ 這裡會走你 Cell 1 的 cleaning + clean cache（returns = close.pct_change）
    rets, dates, assets = load_and_set_data_from_excel(
        xlsx_path,
        sheet_open="OPEN",
        sheet_high="HIGH",
        sheet_low="LOW",
        sheet_close="CLOSE",
        sheet_volume="VOLUME",
        use_clean_cache=False,
        force_rebuild_clean=False,
    )

    registry = build_alpha_registry_strict(alpha_max=alpha_max)
    alpha_dict = {}
    diagnostics = []
    for i, fn in registry.items():
        name = f"alpha_{i:03d}"
        if i in PLACEHOLDER_IDS:
            diagnostics.append({"factor": name, "status": "placeholder"})
            continue
        try:
            val = fn()
            if not isinstance(val, pd.DataFrame):
                raise TypeError("Expected DataFrame")
            alpha_dict[name] = val.replace([np.inf, -np.inf], np.nan)
        except Exception as exc:
            diagnostics.append({"factor": name, "status": "error", "detail": str(exc)})

    def coverage_ratio(df: pd.DataFrame) -> float:
        if df.size == 0:
            return 0.0
        return float(1.0 - df.isna().mean().mean())

    factor_names: list[str] = []
    mats: list[np.ndarray] = []
    coverage_info: dict[str, float] = {}

    for i in range(1, alpha_max + 1):
        k = f"alpha_{i:03d}"
        if k not in alpha_dict:
            continue
        df = alpha_dict[k].reindex(index=dates, columns=assets)
        train_panel = df.iloc[:max(1, int((len(dates)-1)*0.7))]
        cov = coverage_ratio(train_panel)
        coverage_info[k] = cov
        if cov < float(min_coverage) or not (train_panel.std(axis=1, ddof=0) > 1e-12).any():
            diagnostics.append({"factor": k, "status": "insufficient_training_coverage_or_variation", "coverage": cov})
            continue
        diagnostics.append({"factor": k, "status": "kept", "coverage": cov})
        if apply_cs_zscore:
            df = zscore_cs(df)
        df = df.fillna(0.0)
        factor_names.append(k)
        mats.append(df.values[..., None])

    pd.DataFrame(diagnostics).to_csv(os.path.join(os.path.dirname(out_npz), "factor_catalog_diagnostics.csv"), index=False)
    if not factor_names:
        raise RuntimeError("No factor survived coverage filtering.")

    X = np.concatenate(mats, axis=2)  # (T, N, P)

    r_next = rets.values.astype(float)[1:, :]
    # Explicit research convention: unavailable returns are marked zero, not clipped.
    r_next = np.where(np.isfinite(r_next), r_next, 0.0)
    X_used = X[:-1, :, :]
    dates_X = np.array(dates[:-1], dtype="datetime64[ns]")
    dates_r = np.array(dates[1:], dtype="datetime64[ns]")

    np.savez(
        out_npz,
        X_used=X_used,
        r_next=r_next,
        factor_names=np.array(factor_names, dtype=object),
        dates_X=dates_X,
        dates_r=dates_r,
        assets=np.array(assets, dtype=object),
        coverage_json=np.array([json.dumps(coverage_info, ensure_ascii=False)], dtype=object),
        meta=np.array([json.dumps({
            "alpha_max": int(alpha_max),
            "min_coverage": float(min_coverage),
            "apply_cs_zscore": bool(apply_cs_zscore),
            "xlsx_path": os.path.abspath(xlsx_path),
            "returns": "close_pct_change_missing_as_zero_no_clipping",
            "clean_cache": CLEAN_CACHE_NPZ,
            "ignored_return_sheet": return_sheet,
        }, ensure_ascii=False)], dtype=object),
    )

    print(f"[INFO] built cache -> {out_npz}")
    print(f"       X_used={X_used.shape}, r_next={r_next.shape}, P_kept={X_used.shape[2]}")
    return out_npz



def load_features_cache_npz(npz_path: str = FEATURES_NPZ):
    d = np.load(npz_path, allow_pickle=True)
    X_used = d["X_used"]
    r_next = d["r_next"]
    factor_names = list(d["factor_names"].tolist())
    dates_X = d["dates_X"]
    dates_r = d["dates_r"]
    assets = list(d["assets"].tolist())
    coverage_info = {}
    meta = {}
    try:
        coverage_info = json.loads(str(d["coverage_json"][0]))
    except Exception:
        pass
    try:
        meta = json.loads(str(d["meta"][0]))
    except Exception:
        pass
    return X_used, r_next, factor_names, dates_X, dates_r, assets, coverage_info, meta

# =========================================================
# 3) PAC-PPO + CVaR（與參考第三段一致）
# =========================================================
def _log_prob_dirichlet(w: np.ndarray, alpha: np.ndarray) -> float:
    s = float(np.sum(alpha))
    lp = lgamma(s) - float(np.sum([lgamma(a) for a in alpha]))
    lp += float(np.sum((alpha - 1.0) * np.log(np.clip(w, 1e-12, 1.0))))
    return lp

@dataclass
class DirichletPolicy:
    theta: np.ndarray
    temperature: float = 10.0
    alpha_min: float = 1e-3
    alpha_max: float = 1e2
    seed: T.Optional[int] = None
    rng: np.random.Generator = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.rng is None:
            self.rng = np.random.default_rng(self.seed)

    def _alpha_from_X(self, X_t: np.ndarray, temperature: T.Optional[float] = None) -> np.ndarray:
        temp = self.temperature if temperature is None else temperature
        scores = np.exp(np.clip(X_t @ self.theta, -40, 40))
        alpha = temp * (scores + 1e-6)
        return np.clip(alpha, self.alpha_min, self.alpha_max)

    def sample(self, X_t: np.ndarray) -> np.ndarray:
        alpha = self._alpha_from_X(X_t)
        return self.rng.dirichlet(alpha)

    def log_prob(self, w: np.ndarray, X_t: np.ndarray, temperature: T.Optional[float] = None) -> float:
        alpha = self._alpha_from_X(X_t, temperature=temperature)
        return _log_prob_dirichlet(w, alpha)

@dataclass
class PAC_PPO_CVaR_Agent:
    policy: DirichletPolicy
    alpha_cvar: float = 0.05
    cvar_floor: float = -0.02
    clip_eps: float = 0.2
    optim_epochs: int = 5

    # ✅ 台股成本：手續費（買+賣）+ 證交稅（只賣）
    brokerage_bps: float = 14.25   # 手續費：買+賣都收（bps）
    sell_tax_bps: float = 30.0     # 證交稅：只賣出收（bps）

    gamma_trade: float = 1.0

    eta: float = 0.0
    lam: float = 0.0
    lam_lr: float = 5e-3

    factor_contrib_sum: np.ndarray = field(default=None, init=False, repr=False)
    factor_contrib_cnt: float = field(default=0.0, init=False, repr=False)

    seed: int = 123

    def __post_init__(self):
        self._rng = np.random.default_rng(self.seed)

    @staticmethod
    def _ema_no_lookahead(r: np.ndarray, beta: float = 0.9) -> np.ndarray:
        Tlen, N = r.shape
        mu = np.zeros_like(r, dtype=float)
        for n in range(N):
            m = 0.0
            for t in range(Tlen):
                mu[t, n] = m
                m = beta*m + (1.0-beta)*r[t, n]
        return mu

    def _ensure_factor_buffer(self, P: int):
        if self.factor_contrib_sum is None:
            self.factor_contrib_sum = np.zeros(P, dtype=float)
            self.factor_contrib_cnt = 0.0

    # ✅ 台股成本：買賣拆開 -> 手續費(買+賣) + 證交稅(只賣)
    def _tx_cost_tw(self, w_prev: np.ndarray, w_new: np.ndarray) -> float:
        dw = (w_new - w_prev)
        buy_turn  = float(np.sum(np.maximum(dw, 0.0)))
        sell_turn = float(np.sum(np.maximum(-dw, 0.0)))

        brokerage = (self.brokerage_bps * 1e-4) * (buy_turn + sell_turn)
        sell_tax  = (self.sell_tax_bps  * 1e-4) * (sell_turn)
        return float(brokerage + sell_tax)

    def collect_batch(self, X_ep: np.ndarray, r_ep: np.ndarray, bench_ep: np.ndarray):
        Tlen, N, P = X_ep.shape
        W_target = np.zeros((Tlen, N))
        W_exec = np.zeros((Tlen, N))
        rp = np.zeros(Tlen)
        logp_old = np.zeros(Tlen)

        theta_old = self.policy.theta.copy()
        temperature_old = float(self.policy.temperature)
        w_prev = np.full(N, 1.0 / N)

        for t in range(Tlen):
            w_t = self.policy.sample(X_ep[t])
            w_exec = (1.0 - self.gamma_trade) * w_prev + self.gamma_trade * w_t

            # ✅ 台股成本（取代你原本 fee_bps * turnover）
            cost = self._tx_cost_tw(w_prev, w_exec)

            rp[t] = float(np.dot(w_exec, r_ep[t]) - bench_ep[t] - cost)
            logp_old[t] = self.policy.log_prob(w_t, X_ep[t], temperature=temperature_old)

            W_target[t] = w_t
            W_exec[t] = w_exec
            w_prev = w_exec

        Z_ep = float(np.sum(rp))

        return dict(
            theta_old=theta_old,
            temperature_old=temperature_old,
            X=X_ep,
            w_target=W_target,
            w_exec=W_exec,
            rp=rp,
            bench=bench_ep,
            logp_old=logp_old,
            Z=Z_ep,
            r_next=r_ep,
        )

    def _pac_vector_oldtheta(self, X_t: np.ndarray, theta_old: np.ndarray,
                             mu_t: np.ndarray, temperature_old: float) -> np.ndarray:
        scores = np.exp(np.clip(X_t @ theta_old, -40, 40))
        alpha_old = np.clip(temperature_old * (scores + 1e-6),
                            self.policy.alpha_min, self.policy.alpha_max)
        sigma = float(np.sum(alpha_old))
        pi_old = alpha_old / max(sigma, 1e-12)
        mu_port = float(np.dot(pi_old, mu_t))

        cross = (pi_old * (mu_t - mu_port))[:, None] * X_t
        v = np.sum(cross, axis=0)

        nrm = float(np.linalg.norm(v)) + 1e-8
        return v / nrm

    def _compute_cvar_ep(self, rp: np.ndarray) -> T.Tuple[float, float, float]:
        Z = float(np.sum(rp))
        eta = self.eta
        cvar = eta - max(eta - Z, 0.0) / max(self.alpha_cvar, 1e-6)
        return eta, cvar, Z

    def optimize_on_batch(self, batch,
                          lr_theta=5e-3, lr_eta=5e-3, lr_lam=5e-3,
                          mu_beta=0.9, max_global_grad_norm: float = 10.0):
        X = batch["X"]
        W_target = batch["w_target"]
        logp_old = batch["logp_old"]
        rp = batch["rp"]
        Z_ep_old = float(batch["Z"])
        theta_old = batch["theta_old"]
        temperature_old = float(batch["temperature_old"])

        Tlen, N, P = X.shape
        self._ensure_factor_buffer(P)

        mu_tn = self._ema_no_lookahead(batch["r_next"], beta=mu_beta)

        tail_ind = 1.0 + (self.lam / max(self.alpha_cvar, 1e-6)) * float(Z_ep_old < self.eta)

        G_old = rp.copy()
        med = float(np.median(G_old))
        mad = float(np.median(np.abs(G_old - med))) + 1e-8
        w_step = (G_old - med) / mad
        if float(np.std(w_step)) < 1e-6:
            w_step = np.sign(w_step)
            w_step[w_step == 0] = 1.0

        for epoch in range(self.optim_epochs):
            grad_theta = np.zeros_like(self.policy.theta)

            for t in range(Tlen):
                X_t = X[t]
                w_t = W_target[t]

                lp_new = self.policy.log_prob(w_t, X_t)
                dlogp = float(np.clip(lp_new - logp_old[t], -20.0, 20.0))
                ratio = float(np.exp(dlogp))
                r_clip = float(np.clip(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps))

                v_t = self._pac_vector_oldtheta(X_t, theta_old, mu_tn[t], temperature_old)
                weight_t = tail_ind * r_clip * float(w_step[t])

                grad_theta += weight_t * v_t

            gnorm = float(np.linalg.norm(grad_theta))
            if gnorm > max_global_grad_norm:
                grad_theta *= (max_global_grad_norm / gnorm)

            self.policy.theta = self.policy.theta + lr_theta * grad_theta

            if epoch == self.optim_epochs - 1:
                for t in range(Tlen):
                    X_t = X[t]
                    w_t = W_target[t]
                    lp_new = self.policy.log_prob(w_t, X_t)
                    dlogp = float(np.clip(lp_new - logp_old[t], -20.0, 20.0))
                    ratio = float(np.exp(dlogp))
                    r_clip = float(np.clip(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps))
                    v_t = self._pac_vector_oldtheta(X_t, theta_old, mu_tn[t], temperature_old)
                    weight_t = tail_ind * r_clip * float(w_step[t])
                    self.factor_contrib_sum += np.abs(weight_t * v_t)
                    self.factor_contrib_cnt += 1.0

        eta_hat, cvar_hat, Z_hat = self._compute_cvar_ep(rp)

        p_tail = float(Z_hat < self.eta)
        dL_deta = self.lam * (1.0 - p_tail / max(self.alpha_cvar, 1e-6))
        self.eta = self.eta + lr_eta * dL_deta

        tail_term = max(self.eta - Z_hat, 0.0) / max(self.alpha_cvar, 1e-6)
        dL_dlam = (self.eta - tail_term) - self.cvar_floor
        self.lam = max(0.0, self.lam - lr_lam * dL_dlam)

        return {
            "eta": float(self.eta),
            "lambda": float(self.lam),
            "tail_indicator_old": float(Z_ep_old < self.eta),
            "grad_norm": float(gnorm),
        }

    def factor_importance_tables(self, X_sample: np.ndarray, factor_names: T.List[str]):
        if self.factor_contrib_sum is None or self.factor_contrib_cnt == 0:
            dynamic_df = pd.DataFrame({"factor": factor_names, "score": np.nan})
        else:
            avg = self.factor_contrib_sum / max(self.factor_contrib_cnt, 1e-8)
            order = np.argsort(-avg)
            dynamic_df = pd.DataFrame({
                "factor": [factor_names[i] for i in order],
                "score": [float(avg[i]) for i in order]
            })

        theta = self.policy.theta.copy()
        P = theta.size
        stds = []
        for k in range(P):
            s = float(np.nanstd(X_sample[..., k]))
            if not np.isfinite(s) or s < 1e-12:
                s = 1e-12
            stds.append(s)
        stds = np.array(stds)
        score = np.abs(theta) * stds
        order2 = np.argsort(-score)
        coq_df = pd.DataFrame({
            "factor": [factor_names[i] for i in order2],
            "theta": [float(theta[i]) for i in order2],
            "stdX": [float(stds[i]) for i in order2],
            "score": [float(score[i]) for i in order2],
        })
        return dynamic_df, coq_df


# =========================================================
# 4) 單次訓練
# =========================================================
def run_training_pacppo(
    xlsx_path: str,
    episodes: int = 1000,
    seed: int = 42,
    features_npz: str = FEATURES_NPZ,
    heldout_npz: str = HELDOUT_TEST_NPZ,
    alpha_max: int = 292,
    min_coverage: float = 0.30,
    force_rebuild_features: bool = False,
    return_sheet: str = RETURN_SHEET_NAME,
    init_temperature: float = 5.0,
    max_temperature: float = 20.0,
    temp_growth: float = 1.01,
    brokerage_bps: float = 14.25,
    sell_tax_bps: float = 30.0,
    cvar_alpha: float = 0.05,
    cvar_floor: float = -0.02,
    clip_eps: float = 0.2,
    optim_epochs: int = 5,
    lam_lr: float = 5e-3,
):
    build_features_cache_npz(
        xlsx_path=xlsx_path,
        out_npz=features_npz,
        alpha_max=alpha_max,
        min_coverage=min_coverage,
        apply_cs_zscore=True,
        force_rebuild=force_rebuild_features,
        return_sheet=return_sheet,
    )

    X_used, r_next, factor_names, dates_X, dates_r, assets, coverage_info, meta = load_features_cache_npz(features_npz)

    N = len(assets)
    w_bench = np.full(N, 1.0 / N, dtype=float)
    bench_next = (r_next @ w_bench)

    T_total = X_used.shape[0]
    train_size = int(T_total * 0.7)

    X_train = X_used[:train_size]
    r_train = r_next[:train_size]
    bench_train = bench_next[:train_size]

    X_test = X_used[train_size:]
    r_test = r_next[train_size:]
    bench_test = bench_next[train_size:]
    dates_test = dates_r[train_size:]

    np.savez(
        heldout_npz,
        X_test=X_test,
        r_test=r_test,
        bench_test=bench_test,
        dates_test=np.array(dates_test, dtype="datetime64[ns]"),
        assets=np.array(assets, dtype=object),
        factor_names=np.array(factor_names, dtype=object),
    )
    print(f"[INFO] Train size: {train_size}, Test size: {T_total - train_size}")
    print(f"[INFO] Heldout saved -> {heldout_npz}")

    P = X_train.shape[2]
    policy = DirichletPolicy(theta=np.zeros(P, dtype=float),
                             temperature=init_temperature, seed=seed)


    agent = PAC_PPO_CVaR_Agent(
        policy=policy,
        alpha_cvar=cvar_alpha,
        cvar_floor=cvar_floor,
        clip_eps=clip_eps,
        optim_epochs=optim_epochs,
        brokerage_bps=brokerage_bps,
        sell_tax_bps=sell_tax_bps,
        gamma_trade=1.0,
        lam_lr=lam_lr,
        seed=seed,
    )

    
    rng = np.random.default_rng(seed)
    window = max(64, int(X_train.shape[0] * 0.5))
    if train_size < 2 or T_total-train_size < 2:
        raise ValueError("Insufficient training/holdout observations")
    logs = []

    for ep in range(episodes):
        Tlen = X_train.shape[0]
        if Tlen <= window:
            start, end = 0, Tlen
        else:
            start = int(rng.integers(0, Tlen - window + 1))
            end = start + window

        X_ep = X_train[start:end]
        r_ep = r_train[start:end]
        b_ep = bench_train[start:end]

        policy.temperature = min(max_temperature, policy.temperature * temp_growth)

        batch = agent.collect_batch(X_ep, r_ep, b_ep)

        metrics = agent.optimize_on_batch(
            batch,
            lr_theta=5e-3,
            lr_eta=5e-3,
            lr_lam=agent.lam_lr,
            mu_beta=0.9,
        )
        metrics["episode"] = ep + 1
        metrics["temperature"] = float(policy.temperature)
        metrics["mean_rp"] = float(np.mean(batch["rp"]))
        metrics["mean_bench"] = float(np.mean(b_ep))
        logs.append(metrics)

    df_logs = pd.DataFrame(logs)

    out = {
        "theta": agent.policy.theta.tolist(),
        "eta": float(agent.eta),
        "lambda": float(agent.lam),
        "factor_names": list(factor_names),
        "assets": list(assets),
        "final_temperature": float(agent.policy.temperature),
        "coverage": coverage_info,
        "features_npz": str(features_npz),
        "features_meta": meta,
        "heldout_npz": str(heldout_npz),
        "seed": int(seed),
        "episodes": int(episodes),
    }
    with open(f"pacppo_checkpoint_seed{seed}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    dyn_imp, coq_imp = None, None
    try:
        dyn_imp, coq_imp = agent.factor_importance_tables(X_sample=X_train, factor_names=factor_names)
        dyn_imp.to_csv(f"factor_importance_dynamic_pac_run_seed{seed}.csv",
                       index=False, encoding="utf-8-sig")
        coq_imp.to_csv(f"factor_importance_coqueret_run_seed{seed}.csv",
                       index=False, encoding="utf-8-sig")
        print("[INFO] Top factors (dynamic PAC) for this run:")
        print(dyn_imp.head(15))
        print("[INFO] Top factors (Coqueret-scale) for this run:")
        print(coq_imp.head(15))
    except Exception as e:
        print("[WARN] importance not recorded:", e)

    df_logs.to_csv(f"cppo_pacppo_cvar_training_log_seed{seed}.csv",
                   index=False, encoding="utf-8-sig")

    return df_logs, dyn_imp, coq_imp

# =========================================================
# 5) 多次訓練 + 因子排名加總
# =========================================================
def run_multi_training_and_aggregate(
    xlsx_path: str,
    num_runs: int = 50,
    base_seed: int = 42,
    episodes: int = 1000,
    features_npz: str = FEATURES_NPZ,
    heldout_npz: str = HELDOUT_TEST_NPZ,
    alpha_max: int = 292,
    min_coverage: float = 0.30,
    force_rebuild_features: bool = False,
    return_sheet: str = RETURN_SHEET_NAME,
    **train_kwargs,
) -> T.Tuple[pd.DataFrame, pd.DataFrame]:

    build_features_cache_npz(
        xlsx_path=xlsx_path,
        out_npz=features_npz,
        alpha_max=alpha_max,
        min_coverage=min_coverage,
        apply_cs_zscore=True,
        force_rebuild=force_rebuild_features,
        return_sheet=return_sheet,
    )

    all_logs = []
    imp_list = []

    for i in range(num_runs):
        seed_i = base_seed + i
        print("=" * 70)
        print(f"[RUN {i+1}/{num_runs}] seed = {seed_i}")

        logs, dyn_imp, coq_imp = run_training_pacppo(
            xlsx_path=xlsx_path,
            episodes=episodes,
            seed=seed_i,
            features_npz=features_npz,
            heldout_npz=heldout_npz,
            alpha_max=alpha_max,
            min_coverage=min_coverage,
            force_rebuild_features=False,
            return_sheet=return_sheet,
            **train_kwargs,
        )

        logs = logs.copy()
        logs["run"] = i + 1
        all_logs.append(logs)

        if dyn_imp is not None and (not dyn_imp.empty):
            tmp = dyn_imp.copy()
            tmp["run"] = i + 1
            imp_list.append(tmp)

    logs_all = pd.concat(all_logs, ignore_index=True) if all_logs else pd.DataFrame()
    if not logs_all.empty:
        logs_all.to_csv(TRAIN_LOG_ALL_RUNS, index=False, encoding="utf-8-sig")

    if not imp_list:
        print("[WARN] 沒有任何 run 產生有效 dynamic importance，無法加總排名。")
        return logs_all, pd.DataFrame()

    imp_all = pd.concat(imp_list, ignore_index=True)

    rank_sum: dict[str, float] = {}
    count: dict[str, int] = {}

    for run_id in sorted(imp_all["run"].unique()):
        sub = imp_all[imp_all["run"] == run_id].copy()
        sub = sub.sort_values("score", ascending=False).reset_index(drop=True)
        for k, row in enumerate(sub.itertuples(index=False), start=1):
            fac = row.factor
            rank_sum[fac] = rank_sum.get(fac, 0.0) + float(k)
            count[fac] = count.get(fac, 0) + 1

    rows = []
    for fac, rs in rank_sum.items():
        cnt = count.get(fac, 1)
        avg_rank = rs / cnt
        score = -avg_rank
        rows.append({"factor": fac, "avg_rank": avg_rank, "runs": cnt, "score": score})

    agg_df = pd.DataFrame(rows).sort_values("avg_rank").reset_index(drop=True)

    agg_df[["factor", "score"]].to_csv(AGG_IMPORTANCE_CSV, index=False, encoding="utf-8-sig")
    agg_df.to_csv(RANK_AGG_FULL_CSV, index=False, encoding="utf-8-sig")

    print("[INFO] Aggregated factor importance (by rank sum):")
    print(agg_df.head(20))

    return logs_all, agg_df


def rank_to_points(df: pd.DataFrame, factor_col="factor", score_col="score", top_k=None) -> pd.Series:
    """
    df: 需要至少有 factor_col, score_col
    回傳: points (index=factor)
    """
    if df is None or len(df) == 0:
        return pd.Series(dtype=float)

    d = df[[factor_col, score_col]].copy()
    d = d.dropna(subset=[factor_col])
    d[score_col] = pd.to_numeric(d[score_col], errors="coerce")
    d = d.dropna(subset=[score_col])

    # 由大到小排名（score 越大名次越前）
    d = d.sort_values(score_col, ascending=False).reset_index(drop=True)

    if top_k is not None:
        d = d.head(int(top_k)).copy()

    K = len(d)
    if K == 0:
        return pd.Series(dtype=float)

    d["rank"] = np.arange(1, K + 1)  # 1..K
    d["points"] = (K + 1 - d["rank"]).astype(float)  # 第1名K分，第K名1分

    pts = d.set_index(factor_col)["points"]
    # 若同名 factor 重複（理論上不應該），就加總
    pts = pts.groupby(level=0).sum()
    return pts


def aggregate_points(points_list):
    if len(points_list) == 0:
        return pd.DataFrame(columns=["total_points", "appear_cnt"]).set_index(pd.Index([], name="factor"))

    mat = pd.concat(points_list, axis=1).fillna(0.0)
    out = pd.DataFrame({
        "total_points": mat.sum(axis=1),
        "appear_cnt": (mat > 0).sum(axis=1),
    })
    out = out.sort_values(["total_points", "appear_cnt"], ascending=False)
    out.index.name = "factor"
    return out, mat

