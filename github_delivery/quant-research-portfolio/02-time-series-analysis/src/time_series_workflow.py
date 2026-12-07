#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""時間序列研究，三模式、三階段。Python >=3.10
pip install numpy pandas scipy "statsmodels>=0.14" "arch>=7" openpyxl
python time_series_workflow.py --init-config research.json
python time_series_workflow.py --config research.json
python time_series_workflow.py --demo
可在 Notebook 分段呼叫 clean、fit_fold、evaluate 或 run(Config(...))。
路徑均相對於設定檔。CSV / Excel / Parquet（後者另裝 pyarrow）。
長表每個標的每期一筆，value 是當期可知的觀測，return 為小數簡單報酬。
kind=price 以對數報酬建模，kind=level 保留原始單位。額外變數必須採當期版本。
close、open 為選填且應有一致的股利與公司行動處理。訊號 t，下一期同價別進場，
再下一期同價別出場。純序列沒有價格只驗證預測。月份切分以觀測期數計算。
模型輸出依訓練樣本參數，逐期更新狀態，驗證選模，測試不選模。
輸入範例：股票長表設 mode=panel、kind=price、date=年月日、entity=證券代碼、
value=調整收盤價、open=調整開盤價。純總體序列設 mode=single_series、kind=level。
月末日期×股票的單一數值表可設 layout=wide，另以 sheet 指定工作表。
月頻預設 60/12/12、step=12。日頻、週頻視窗均以該頻率的期數解讀。
期末標籤不代表實際發布時間。需開收盤回測時應以日頻資料配交易日曆。
對停牌、下市、換月及股息須先提供可信的執行價格與報酬口徑。
折內固定可投資集合，僅以前置歷史決定資格。若測試期缺值會報錯並標記標的。
本研究模擬允許放空，未建模成交量、衝擊與撮合。每折起始空倉、末期平倉。
交易用 t 期訊號預測 t+1，檢查延至 t+1 成交後至 t+2 的可交易成效。
選模與結果：selected_models.csv 為每折每標的結果，候選、縮減與失敗原因在各折子目錄。
forecast_metrics.csv 與交易 metrics.csv 分別回答預測與交易問題。成本為單邊 bps。
PDF 的 HSMM、SVAR、SVECM、BVAR/FAVAR、DCC/BEKK、點過程等延伸模型未實作；
亦未實作所有專用檢定（例如 Bai–Perron、Hansen 門檻 bootstrap、SPA/MCS）。
IGARCH 是獨立受限估計搭配驗證比較。稀少的尾端違反與短測試窗只宜作描述。
"""

from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import tempfile
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy
import statsmodels.api as sm
from statsmodels.stats import diagnostic as dg
from statsmodels.tsa import stattools as ts
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.vector_ar.vecm import VECM, select_coint_rank
from arch import arch_model
from arch.unitroot import ADF, KPSS, PhillipsPerron, DFGLS, ZivotAndrews, VarianceRatio


@dataclass
class Config:
    input: str = "data.csv"
    output: str = "time_series_results"
    mode: str = "single_series"
    layout: str = "long"  # long / wide；wide 為每列一期、每行一個標的
    sheet: str | int = 0  # Excel 工作表名稱或從 0 開始的位置
    date: str = "date"
    entity: str = "entity_id"
    value: str = "value"
    kind: str = "level"  # level / return / price
    open: str | None = None
    close: str | None = None
    features: list[str] = field(default_factory=list)
    available_at: str | None = None  # 整筆資料（含外生變數）首次可用時間
    frequency: str = "monthly"  # monthly / quarterly / annual / daily / weekly
    calendar: str | None = None  # 第一欄為決策日期，日頻建議提供交易日曆
    aggregate: bool = False  # 同一期多筆：價/水準取最後值、簡單報酬複利、開盤取首筆
    holdout_start: str | None = None  # 含此日起完全排除
    train: int = 60
    validation: int = 12
    test: int = 12
    step: int = 12
    max_ar: int = 2
    max_ma: int = 1
    season: int = 0
    alpha: float = 0.05
    parsimony_tolerance: float = 0.01  # 驗證 MSE 差距在此比例內選較少參數
    min_cross_section: int = 6
    quantile_groups: int = 5
    min_time_series_train: int = 12
    cost_bps: float = 5.0
    borrow_bps_per_period: float = 0.0
    risk_free_rate_annual: float = 0.0
    cvar_confidence: float = 0.95
    bootstrap_reps: int = 500
    block_length: int = 6
    seed: int = 41
    plots: bool = False  # 另需 matplotlib
    advanced: bool = True

    def validate(self):
        if self.mode not in (
            "panel",
            "single_entity",
            "single_series",
        ) or self.kind not in ("price", "return", "level"):
            raise ValueError("mode 或 kind 無效")
        if (
            self.frequency not in PERIODS
            or min(self.train - 31, self.validation - 1, self.test - 1, self.step) < 1
            or self.step < self.test
        ):
            raise ValueError(
                "檢查頻率及視窗；train >= 32，validation/test >= 2，step >= test"
            )
        if not (
            0 < self.alpha < 0.5
            and 0.5 < self.cvar_confidence < 1
            and self.risk_free_rate_annual > -1
        ):
            raise ValueError("檢查檢驗與風險參數")
        if (
            min(
                self.cost_bps,
                self.borrow_bps_per_period,
                self.max_ar,
                self.max_ma,
                self.season,
                self.parsimony_tolerance,
            )
            < 0
            or self.season == 1
        ):
            raise ValueError("成本、落後期或容忍值無效")
        if (
            self.bootstrap_reps < 100
            or self.block_length < 1
            or self.min_cross_section < 3
            or self.quantile_groups < 2
        ):
            raise ValueError("檢查 bootstrap 與截面設定")


PERIODS = {
    "monthly": ("M", 12),
    "quarterly": ("Q", 4),
    "annual": ("Y", 1),
    "weekly": ("W-SUN", 52),
    "daily": ("D", 252),
}
EvaluationError = ValueError


def read_table(path, dtype=None, sheet=0):
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path, dtype=dtype, sheet_name=sheet)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, dtype=dtype)


def dates_from(values):
    """辨識 TEJ 常見 YYYYMM、YYYYMMDD，避免整數被解讀為 Unix 奈秒。"""
    text = values.astype("string").str.strip()
    for length, fmt in [(8, "%Y%m%d"), (6, "%Y%m"), (4, "%Y")]:
        if text.str.fullmatch(r"[0-9]{" + str(length) + "}").fillna(False).all():
            return pd.to_datetime(text, format=fmt, errors="raise")
    return pd.to_datetime(text, errors="raise")


# 第一部分：可稽核的共用長表
def clean(c):
    c.validate()
    raw = read_table(
        c.input, {c.entity: str} if c.mode != "single_series" else None, c.sheet
    )
    if c.layout == "wide":
        if (
            c.open
            or c.close
            or c.features
            or c.available_at
            or c.mode == "single_series"
        ):
            raise ValueError(
                "寬表僅供 panel/single_entity 的單一測量值；多欄位請使用長表"
            )
        keys = [c.date] + [k for k in ("data_split", "final_holdout") if k in raw]
        raw = raw.melt(
            id_vars=keys, var_name=c.entity, value_name="__observation__"
        ).rename(columns={"__observation__": c.value})
    elif c.layout != "long":
        raise ValueError("layout 只接受 long 或 wide")
    total = len(raw)
    if "data_split" in raw:
        raw = raw[
            ~raw.data_split.astype(str)
            .str.strip()
            .str.lower()
            .isin(["holdout", "final_holdout"])
        ].copy()
    if "final_holdout" in raw:
        raw = raw[~bools(raw.final_holdout)].copy()
    if c.holdout_start:
        raw = raw.loc[dates_from(raw[c.date]) < pd.Timestamp(c.holdout_start)].copy()
    if raw.empty:
        raise ValueError("排除 holdout 後無資料")
    time = dates_from(raw[c.date])
    if time.isna().any():
        raise ValueError("缺觀測日期")
    if c.available_at:
        release = dates_from(raw[c.available_at])
        if release.isna().any() or (release > time).any():
            raise ValueError("當期尚未發布；請先依實際發布時點與 vintage 對齊")
    if (
        c.mode == "single_series"
        and c.entity in raw
        and raw[c.entity].nunique(dropna=False) > 1
    ):
        raise ValueError("單一序列收到多個標的")
    entity = (
        pd.Series("__GLOBAL__", index=raw.index)
        if c.mode == "single_series"
        else raw[c.entity].astype("string")
    )
    if entity.isna().any() or entity.str.strip().eq("").any():
        raise ValueError("缺 entity_id")
    f = pd.DataFrame({"timestamp": time, "entity_id": entity})
    cols = {"value": c.value, **{f"x_{i}": col for i, col in enumerate(c.features)}}
    for name, col in (
        ("open", c.open),
        ("close", c.close or (c.value if c.kind == "price" else None)),
    ):
        if col:
            cols[name] = col
    for name, col in cols.items():
        f[name] = pd.to_numeric(raw[col], errors="raise").replace(
            [np.inf, -np.inf], np.nan
        )
        if (name in ("open", "close") or (name == "value" and c.kind == "price")) and (
            f[name] <= 0
        ).any():
            raise ValueError(f"{col} 有非正價格")
    if c.kind == "return" and (f.value < -1).any():
        raise ValueError("簡單報酬低於 -100%")
    f = f.drop_duplicates().sort_values(["entity_id", "timestamp"])
    if f.duplicated(["timestamp", "entity_id"]).any():
        raise ValueError("同時點同標的有衝突紀錄")
    n = f.entity_id.nunique()
    if (c.mode == "panel" and n < 2) or (c.mode != "panel" and n != 1):
        raise ValueError("研究模式與標的數不符")
    freq = PERIODS[c.frequency][0]
    f["period"] = f.timestamp.dt.to_period(freq)
    keys = ["period", "entity_id"]
    if f.duplicated(keys).any() and not c.aggregate:
        raise ValueError("同一期間多筆資料；請確認頻率並啟用 aggregate")
    grouped = f.groupby(keys, sort=True)
    data = grouped.tail(1).set_index(keys)[list(cols)].sort_index()
    if "open" in cols:
        data["open"] = grouped.head(1).set_index(keys).open
    if c.kind == "return" and c.aggregate:
        data["value"] = grouped.value.agg(lambda s: (1 + s).prod(skipna=False) - 1)
    periods = f.period.sort_values().unique()
    if c.calendar:
        cal = dates_from(read_table(c.calendar).iloc[:, 0]).dt.to_period(freq)
        if cal.duplicated().any() or not set(periods) <= set(cal):
            raise ValueError("日曆重複或缺少觀測日")
        periods = cal[(cal >= periods[0]) & (cal <= periods[-1])].sort_values()
    elif c.frequency != "daily":
        periods = pd.period_range(periods[0], periods[-1], freq=freq)
    data = data.reindex(
        pd.MultiIndex.from_product([periods, sorted(f.entity_id.unique())], names=keys)
    ).reset_index()
    # 期末標籤是邏輯決策期；日曆時間若要求盤中精度，應在輸入端以發布時間控制。
    data["decision_time"] = data.pop("period").dt.to_timestamp(how="end").dt.normalize()
    if c.holdout_start:
        data = data[data.decision_time < pd.Timestamp(c.holdout_start)].copy()
    data["y"] = (
        np.log(data.value).groupby(data.entity_id).diff()
        if c.kind == "price"
        else data.value
    )
    data["research_mode"] = c.mode
    return data, {
        "source_rows": total,
        "in_scope_unique_rows": len(f),
        "entities": n,
        "missing_target": int(data.y.isna().sum()),
        "features": cols,
        "calendar": c.calendar
        or ("union_of_observed_dates" if c.frequency == "daily" else freq),
    }


# 第二部分：訓練期辨識、一般至特殊縮減、候選模型與兩輪診斷
def stationarity(y):
    out = {}
    for key, fn in {
        "ADF": ADF,
        "KPSS": KPSS,
        "PP": PhillipsPerron,
        "DFGLS": DFGLS,
        "ZA": ZivotAndrews,
        "VR": VarianceRatio,
    }.items():
        try:
            out[key] = float(fn(y).pvalue)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            out[key + "_error"] = str(exc)
    return out


def diagnostics(e, k=0):
    e = np.asarray(e)
    lag = min(len(e) // 3, max(k + 1, min(10, len(e) // 5)))
    if lag <= k or len(e) < 10 or np.std(e) < 1e-14:
        return {"LB": np.nan, "ARCH": np.nan}
    lb = dg.acorr_ljungbox(e, lags=[lag], model_df=k, boxpierce=True)
    return {
        "LB": float(lb.lb_pvalue.iloc[0]),
        "BP_portmanteau": float(lb.bp_pvalue.iloc[0]),
        "LB_sq": float(dg.acorr_ljungbox(e**2, lags=[lag]).lb_pvalue.iloc[0]),
        "ARCH": float(dg.het_arch(e, nlags=min(5, lag), ddof=k)[1]),
        "JB": float(stats.jarque_bera(e).pvalue),
        "DW": float(sm.stats.durbin_watson(e)),
    }


def regress_features(z, name, params):
    if name == "SETAR":
        gate = (z > params[0]).astype(float)
    elif name == "LSTAR":
        gate = stats.logistic.cdf((z - params[0]) * params[1])
    else:
        gate = 1 - np.exp(-params[1] * (z - params[0]) ** 2)
    return np.column_stack([np.ones(len(z)), z, gate, z * gate])


def fit_mean(y, X, n, v, c, log):
    """候選參數只用 y[:n]。全段濾波輸出均為 predicted（看到當期實現值之前）。"""
    scale = np.std(y[:n])
    if scale < 1e-14:
        raise ValueError("訓練期常數序列，無法辨識動態")
    center = np.mean(y[:n])
    z = (y - center) / scale
    u = stationarity(z[:n])
    first = stationarity(np.diff(z[:n]))
    d = int(u.get("ADF", 1) >= c.alpha and u.get("KPSS", 0) < c.alpha)
    log["stationarity"] = {"level": u, "difference": first, "base_d": d}
    zz = np.diff(z[:n]) if d else z[:n]
    l = min(12, len(zz) // 3)
    log.update(acf=ts.acf(zz, nlags=l).tolist(), pacf=ts.pacf(zz, nlags=l).tolist())
    med = np.median(y[:n])
    mad = np.median(abs(y[:n] - med))
    log["training_mad_flags"] = (
        int(np.sum(abs(y[:n] - med) * 0.67449 > 3.5 * mad)) if mad else None
    )
    burn = max(4, c.max_ar + c.max_ma + 1)
    records = []
    predictions = {}

    def record(name, p, k, info=None):
        p = np.asarray(p, dtype=float)
        if p.shape != z.shape or not np.isfinite(p[burn : n + v]).all():
            raise ValueError("非有限或不完整的逐期預測")
        e = z[burn:n] - p[burn:n]
        diag = diagnostics(e, (info or {}).get("dynamic_df", 0))
        mse = np.mean((z[n : n + v] - p[n : n + v]) ** 2)
        records.append(
            dict(name=name, k=k, validation_mse=mse * scale**2, **diag, **(info or {}))
        )
        predictions[name] = p * scale + center

    # 基準值與隨機漫步（含漂移）均可被選出。
    prev = np.r_[z[0], z[:-1]]
    if c.kind in ("return", "price"):
        record("zero expected return", np.full(len(z), -center / scale), 0)
        predictions["zero expected return"] = np.zeros(len(z))
    record("constant mean", np.zeros(len(z)), 1)
    record("random walk", prev, 0)
    record("random walk + drift", prev + np.mean(np.diff(z[:n])), 1)
    log["failures"] = {}

    def failure(name, exc):
        log["failures"][str(name)] = str(exc)

    trend = "c"
    seasonal = [(0, 0, 0, 0)]
    if c.season and n >= 3 * c.season and c.season < n // 2:
        seasonal.extend([(1, 0, 0, c.season), (0, 1, 1, c.season)])
    elif c.season:
        failure("seasonal", "訓練期不足三個季節週期")

    def sar(p, q, D, s, extra=None):
        return SARIMAX(
            z[:n],
            order=(p, D, q),
            seasonal_order=s,
            trend=trend,
            exog=extra,
            enforce_stationarity=True,
            enforce_invertibility=True,
        )

    fits = {}
    for D in sorted(
        {d, 0, 1} if u.get("KPSS", 0) < c.alpha or u.get("ADF", 1) >= c.alpha else {0}
    ):
        for p in range(c.max_ar + 1):
            for q in range(c.max_ma + 1):
                for s in seasonal:
                    key = (p, D, q, s)
                    try:
                        model = sar(p, q, D, s)
                        res = model.fit(disp=False)
                        if not res.mle_retvals["converged"] or any(
                            np.any(abs(a) <= 1) for a in (res.arroots, res.maroots)
                        ):
                            raise ValueError("未收斂或根違反限制")
                        fits[key] = res
                    except Exception as exc:
                        failure(key, exc)
    # 同條件、同樣本、同差分階數比較；逐次去掉最高階不顯著項。
    log["reduction"] = []
    keep = set(fits)
    for key in sorted(fits, key=lambda a: -sum((a[0], a[2]))):
        p, D, q, s = key
        r = fits[key]
        for index, term in ((0, f"ar.L{p}"), (2, f"ma.L{q}")):
            small = list(key)
            small[index] -= 1
            other = fits.get(tuple(small))
            if other is None or term not in r.param_names:
                continue
            wald = float(r.pvalues[r.param_names.index(term)])
            lr = 2 * (r.llf - other.llf)
            lr_p = stats.chi2.sf(max(0, lr), 1)
            passed = (
                lr >= -1e-5 and wald > c.alpha and lr_p > c.alpha and other.bic <= r.bic
            )
            # 在受限 MLE 處，以逐期 score 的 OPG 估計 LM；病態矩陣列為不可用。
            lm_p = np.nan
            try:
                restricted = dict(zip(other.param_names, other.params))
                theta = np.asarray(
                    [restricted.get(param, 0.0) for param in r.param_names]
                )
                scores = r.model.score_obs(theta)[r.loglikelihood_burn :]
                gram = scores.T @ scores
                total = scores.sum(axis=0)
                if np.linalg.cond(gram) < 1e10:
                    lm_p = stats.chi2.sf(
                        max(0.0, total @ np.linalg.solve(gram, total)), 1
                    )
            except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                pass
            if passed:
                full_lb = diagnostics(r.resid[burn:], p + q + s[0] + s[2])["LB"]
                reduced_lb = diagnostics(other.resid[burn:], p + q + s[0] + s[2] - 1)[
                    "LB"
                ]
                if full_lb >= c.alpha and not reduced_lb >= c.alpha:
                    passed = False
            log["reduction"].append(
                dict(
                    full=str(key),
                    reduced=str(small),
                    term=term,
                    wald_p=wald,
                    LR_p=lr_p,
                    LM_OPG_approx_p=lm_p,
                    accepted=bool(passed),
                )
            )
            if passed:
                keep.discard(key)
                break
    for key in sorted(keep):
        r = fits[key]
        name = "SARIMA" + str(key)
        try:
            pred = r.apply(z, refit=False).get_prediction().predicted_mean
            roots = [abs(a - b) for a in r.arroots for b in r.maroots]
            record(
                name,
                pred,
                len(r.params),
                dict(
                    dynamic_df=key[0] + key[2] + key[3][0] + key[3][2],
                    AIC=r.aic,
                    AICc=r.aicc,
                    BIC=r.bic,
                    HQIC=r.hqic,
                    min_common_root_distance=min(roots, default=np.nan),
                    params=dict(zip(r.param_names, r.params)),
                ),
            )
        except Exception as exc:
            failure(name, exc)
    if c.advanced:
        # 三種非線性自迴歸。門檻與平滑度僅以 Train SSE 搜尋。
        for name in ("SETAR", "LSTAR", "ESTAR"):
            best = None
            for threshold in np.quantile(prev[1:n], [0.25, 0.5, 0.75]):
                for slope in ([1] if name == "SETAR" else [1, 4]):
                    H = regress_features(prev, name, (threshold, slope))
                    r = sm.OLS(z[1:n], H[1:n]).fit()
                    if best is None or r.ssr < best[0]:
                        best = (r.ssr, H @ r.params)
            record(name, best[1], 5 if name == "SETAR" else 6)
        try:
            r = sm.tsa.UnobservedComponents(z[:n], level="local linear trend").fit(
                disp=False
            )
            if not r.mle_retvals["converged"]:
                raise ValueError("未收斂")
            record(
                "local linear trend Kalman",
                r.apply(z).get_prediction().predicted_mean,
                len(r.params),
            )
        except Exception as exc:
            failure("Kalman", exc)
        try:
            make = lambda a: sm.tsa.MarkovRegression(
                a, k_regimes=2, trend="c", switching_variance=True
            )
            r = make(z[:n]).fit(disp=False, maxiter=150)
            filt = make(z).filter(r.params)
            probs = filt.predicted_marginal_probabilities
            if not r.mle_retvals["converged"] or min(probs[:n].sum(axis=0)) < 5:
                raise ValueError("未收斂或狀態有效樣本過少")
            means = [
                r.params[r.model.param_names.index(f"const[{j}]")] for j in range(2)
            ]
            record("Markov switching", probs @ means, len(r.params))
        except Exception as exc:
            failure("Markov switching", exc)
        try:
            from arch.univariate import ARCHInMean, GARCH

            joint = ARCHInMean(
                z[:n], lags=1, volatility=GARCH(1, 0, 1), form="vol", rescale=False
            ).fit(disp="off", show_warning=False)
            a = joint.params
            if (
                joint.convergence_flag
                or a["alpha[1]"] + a["beta[1]"] >= 1
                or abs(a.iloc[1]) >= 1
            ):
                raise ValueError("未收斂或非平穩")
            h = np.empty(len(z))
            h[:n] = np.asarray(joint.conditional_volatility) ** 2
            h[0] = h[1]
            p = np.empty(len(z))
            for j in range(len(z)):
                if j >= n:
                    h[j] = (
                        a.omega
                        + a["alpha[1]"] * (z[j - 1] - p[j - 1]) ** 2
                        + a["beta[1]"] * h[j - 1]
                    )
                p[j] = a.Const + a.iloc[1] * prev[j] + a.kappa * np.sqrt(h[j])
            record(
                "AR(1)-GARCH-in-mean",
                p,
                len(a),
                dict(params=a.to_dict(), kappa_p=joint.pvalues["kappa"]),
            )
        except Exception as exc:
            failure("GARCH-in-mean", exc)
        # 截斷分數差分 ARFIMA(0,d,0)，固定 Train 網格估計，明列截斷長度。
        L = min(24, n // 3)
        best = None
        for frac in np.arange(0.05, 0.5, 0.05):
            weights = np.cumprod([(k - 1 - frac) / k for k in range(1, L + 1)])
            p = np.zeros(len(z))
            for k, w in enumerate(weights, 1):
                p[k:] -= w * z[:-k]
            loss = np.mean((z[L:n] - p[L:n]) ** 2)
            if best is None or loss < best[0]:
                best = (loss, p, frac)
        record(
            "truncated ARFIMA(0,d,0)",
            best[1],
            2,
            dict(fractional_d=best[2], truncation=L),
        )
    if X.shape[1]:
        # 所有外生觀測至多用上一期；系統模型同時預測整個向量。
        A = np.column_stack([z, X])
        lag = np.vstack([A[0], A[:-1]])
        try:
            H = sm.add_constant(lag, has_constant="add")
            r = sm.OLS(z[1:n], H[1:n]).fit()
            record("ARDL(1,1) lagged X", H @ r.params, len(r.params))
            if c.advanced and n > 4 * A.shape[1] + 8:
                from statsmodels.tsa.ardl import UECM

                m = UECM(z[:n], 1, X[:n], 1, trend="c").fit()
                b = m.bounds_test(case=3)
                pv = b.pvalue if hasattr(b, "pvalue") else b.p_values
                stat = b.statistic if hasattr(b, "statistic") else b.stat
                log["ARDL_bounds"] = {
                    "stat": stat,
                    "p_lower": pv.iloc[0],
                    "p_upper": pv.iloc[1],
                    "condition": "條件於各序列最高 I(1) 及外生性假設",
                }
        except Exception as exc:
            failure("ARDL", exc)
        try:
            units = [stationarity(A[:n, j]) for j in range(A.shape[1])]
            log["system_unit_tests"] = units
            if all(t["ADF"] < c.alpha and t["KPSS"] >= c.alpha for t in units):
                r = sm.tsa.VAR(A[:n]).fit(
                    maxlags=min(3, (n - 2) // (2 * A.shape[1])), ic="bic", trend="c"
                )
                if not r.is_stable():
                    raise ValueError("VAR 不穩定")
                p = np.tile(r.intercept[0], len(z))
                for k, B in enumerate(r.coefs, 1):
                    p[k:] += A[:-k] @ B[0]
                record("VAR", p, r.params.shape[0])
                if r.k_ar:
                    log["granger_X_to_y_p"] = r.test_causality(
                        0, list(range(1, A.shape[1]))
                    ).pvalue
            elif all(
                t["ADF"] >= c.alpha and t["KPSS"] < c.alpha for t in units
            ) and all(ADF(np.diff(a)).pvalue < c.alpha for a in A[:n].T):
                if A.shape[1] == 2:
                    log["Engle_Granger_p"] = ts.coint(A[:n, 0], A[:n, 1])[1]
                rank = select_coint_rank(A[:n], 0, 1).rank
                log["johansen_rank"] = rank
                if 0 < rank < A.shape[1]:
                    r = VECM(
                        A[:n], k_ar_diff=1, coint_rank=rank, deterministic="co"
                    ).fit()
                    p = np.full(len(z), float(r.const[0, 0]))
                    for k, B in enumerate(r.var_rep, 1):
                        p[k:] += A[:-k] @ B[0]
                    record("VECM", p, 2 * A.shape[1] + 1)
                else:
                    failure("VECM", "Johansen rank 不支持部分共整合")
            else:
                failure("VAR/VECM", "整合階數不一致或證據不足")
        except Exception as exc:
            failure("VAR/VECM", exc)
    frame = pd.DataFrame(records)
    eligible = frame[frame.LB >= c.alpha]
    if eligible.empty:
        log["mean_warning"] = "所有候選仍有殘差相關或樣本不足，以驗證誤差暫選"
        eligible = frame
    best = eligible.validation_mse.min()
    chosen = (
        eligible[eligible.validation_mse <= best * (1 + c.parsimony_tolerance)]
        .sort_values(["k", "validation_mse"])
        .iloc[0]["name"]
    )
    return chosen, predictions[chosen], records, burn


def fit_risk(errors, n, v, c, log):
    """以訓練殘差標準差縮放，固定參數逐期遞推。驗證以相同觀測的 QLIKE 比較。"""
    from scipy.optimize import minimize
    from arch.univariate import Normal, StudentsT

    scale = np.std(errors[:n])
    if scale < 1e-14:
        raise ValueError("零殘差變異")
    e = errors / scale
    records = []
    paths = {}

    def add(name, h, dist, dp, k, info):
        if not np.all(np.isfinite(h[: n + v])) or np.min(h[: n + v]) <= 0:
            raise ValueError("變異數無效")
        z = e[:n] / np.sqrt(h[:n])
        diag = diagnostics(z)
        val = h[n : n + v] * scale**2
        loss = np.mean(np.log(val) + errors[n : n + v] ** 2 / val)
        q = 1 - c.cvar_confidence
        quant = float(dist.ppf(q, dp))
        tail = float(dist.partial_moment(1, quant, dp)) / q
        records.append(dict(name=name, k=k, validation_qlike=loss, **diag, **info))
        paths[name] = (h * scale**2, quant, tail, dist, dp)

    dist = Normal()
    add("constant normal", np.full(len(e), np.mean(e[:n] ** 2)), dist, [], 1, {})
    z = e[: n - 1]
    sign = (z < 0).astype(float)
    R = sm.OLS(
        e[1:n] ** 2,
        sm.add_constant(np.c_[sign, sign * z, (1 - sign) * z], has_constant="add"),
    ).fit()
    log["Engle_Ng_joint_p"] = float(R.f_pvalue)
    specs = [
        ("ARCH", 1, 0, 0),
        ("GARCH", 1, 0, 1),
        ("GARCH", 1, 1, 1),
        ("EGARCH", 1, 1, 1),
    ]
    for typ, p, o, q in specs:
        for distribution in (
            ["normal", "t", "ged", "skewt"] if c.advanced else ["normal", "t"]
        ):
            name = f"{'GJR' if typ=='GARCH' and o else typ}-{distribution}"
            try:
                r = arch_model(
                    e[:n],
                    mean="Zero",
                    vol=typ,
                    p=p,
                    o=o,
                    q=q,
                    dist=distribution,
                    rescale=False,
                ).fit(disp="off", show_warning=False)
                if r.convergence_flag:
                    raise ValueError("最佳化未收斂")
                a = r.params
                alpha = a["alpha[1]"]
                beta = a.get("beta[1]", 0.0)
                gamma = a.get("gamma[1]", 0.0)
                dist = r.model.distribution
                dp = [a[s] for s in dist.parameter_names()]
                persistence = (
                    beta
                    if typ == "EGARCH"
                    else alpha + beta + gamma * dist.partial_moment(2, 0.0, dp)
                )
                if abs(persistence) >= 1 - 1e-7:
                    raise ValueError("平穩限制不成立；另比較受限 IGARCH")
                h = np.empty(len(e))
                h[:n] = np.asarray(r.conditional_volatility) ** 2
                for t in range(n, len(e)):
                    prev = e[t - 1]
                    if typ == "EGARCH":
                        innovation = prev / np.sqrt(h[t - 1])
                        # arch 的 EGARCH 使用 sqrt(2/pi) 中心化
                        h[t] = np.exp(
                            a.omega
                            + alpha * (abs(innovation) - np.sqrt(2 / np.pi))
                            + gamma * innovation
                            + beta * np.log(h[t - 1])
                        )
                    else:
                        h[t] = (
                            a.omega
                            + (alpha + gamma * (prev < 0)) * prev**2
                            + beta * h[t - 1]
                        )
                add(
                    name,
                    h,
                    dist,
                    dp,
                    len(a),
                    dict(persistence=persistence, params=a.to_dict()),
                )
            except Exception as exc:
                log["failures"][name] = str(exc)
    if c.advanced:
        try:
            r = arch_model(
                e[:n], mean="Zero", vol="FIGARCH", p=1, q=1, dist="t", rescale=False
            ).fit(disp="off", show_warning=False)
            if r.convergence_flag:
                raise ValueError("未收斂")
            vol = r.model.volatility
            bounds = vol.variance_bounds(e[:n])
            bounds = np.vstack([bounds, np.tile(bounds[-1], (len(e) - n, 1))])
            h = vol.compute_variance(
                r.params[vol.parameter_names()].to_numpy(),
                e,
                np.empty(len(e)),
                vol.backcast(e[:n]),
                bounds,
            )
            add(
                "FIGARCH-t",
                h,
                r.model.distribution,
                [r.params["nu"]],
                len(r.params),
                dict(params=r.params.to_dict()),
            )
        except Exception as exc:
            log["failures"]["FIGARCH-t"] = str(exc)

    # 獨立估計 alpha+beta=1 的受限候選。邊界限制不套一般卡方 LR。
    def integrated(par, arr):
        h = np.empty(len(arr))
        h[0] = np.mean(e[:n] ** 2)
        for i in range(1, len(arr)):
            h[i] = par[0] + par[1] * arr[i - 1] ** 2 + (1 - par[1]) * h[i - 1]
        return h

    for heavy in (False, True):
        name = "IGARCH-t" if heavy else "IGARCH-normal"
        dist = StudentsT() if heavy else Normal()

        def objective(par):
            return -dist.loglikelihood(par[2:], e[:n], integrated(par, e[:n]))

        try:
            r = minimize(
                objective,
                [0.01, 0.08, 8.0] if heavy else [0.01, 0.08],
                bounds=[(1e-9, 10), (0.0001, 0.9999)] + ([(2.1, 150)] if heavy else []),
            )
            if not r.success:
                raise ValueError(r.message)
            add(
                name,
                integrated(r.x, e),
                dist,
                r.x[2:],
                len(r.x),
                dict(persistence=1, params=r.x.tolist()),
            )
        except Exception as exc:
            log["failures"][name] = str(exc)
    table = pd.DataFrame(records)
    eligible = table[(table.ARCH >= c.alpha) & (table.LB_sq >= c.alpha)]
    if eligible.empty:
        eligible = table
        log["risk_warning"] = "所有候選仍有平方殘差相關或診斷不可用"
    winner = eligible.sort_values(["validation_qlike", "k"]).iloc[0]["name"]
    return winner, paths[winner], records


def additional_tests(y, pred, burn, c):
    """OLS 輔助迴歸檢驗與入選模型創新檢驗分開記錄；長記憶估計對斷裂敏感。"""
    from scipy.optimize import minimize_scalar

    result = {}

    def test(key, fn):
        try:
            result[key] = fn()
        except Exception as exc:
            result[key + "_error"] = str(exc)

    n = len(y)
    # 在水準上同時考慮確定性趨勢。
    test("ADF_trend_p", lambda: ADF(y, trend="ct").pvalue)
    test("KPSS_trend_p", lambda: KPSS(y, trend="ct").pvalue)
    lag = sm.add_constant(y[:-1], has_constant="add")
    r = sm.OLS(y[1:], lag).fit()
    test("aux_AR1_BG_p", lambda: dg.acorr_breusch_godfrey(r, nlags=min(4, n // 8))[1])
    test("aux_AR1_BP_p", lambda: dg.het_breuschpagan(r.resid, lag)[1])
    test("aux_AR1_White_p", lambda: dg.het_white(r.resid, lag)[1])
    test(
        "aux_AR1_RESET_p", lambda: float(dg.linear_reset(r, power=3, use_f=True).pvalue)
    )
    test("aux_AR1_CUSUM_p", lambda: dg.breaks_cusumolsresid(r.resid, ddof=2)[1])
    residual = y[burn:] - pred[burn:]
    if len(residual) <= 2000:
        test("innovations_BDS_dim2_p", lambda: float(ts.bds(residual, max_dim=2)[1]))
    if c.season and n >= 3 * c.season:
        groups = [y[k :: c.season] for k in range(c.season)]
        test("seasonal_mean_ANOVA_screen_p", lambda: stats.f_oneway(*groups).pvalue)
    m = int(np.sqrt(n))
    omega = 2 * np.pi * np.arange(1, m + 1) / n
    intensity = abs(np.fft.rfft(y - y.mean())[1 : m + 1]) ** 2 / n
    if np.all(intensity > 0):
        reg = sm.OLS(
            np.log(intensity), sm.add_constant(-2 * np.log(2 * np.sin(omega / 2)))
        ).fit()
        result["GPH_d"] = reg.params[1]
        result["local_Whittle_d"] = minimize_scalar(
            lambda d: np.log(np.mean(intensity * omega ** (2 * d)))
            - 2 * d * np.mean(np.log(omega)),
            bounds=(-0.49, 0.49),
            method="bounded",
        ).x
        result["spectral_bandwidth"] = m
    return result


def fit_fold(df, n, v, c):
    y = df.y.to_numpy(float)
    X = df.filter(regex=r"^x_\d+$").to_numpy(float)
    if not np.isfinite(y).all() or not np.isfinite(X).all():
        raise ValueError(
            "視窗內有缺值，請依交易日曆、上市期間與發布時間核對；禁止跨缺口拼接或事後排除標的"
        )
    log = {}
    mean, pred, means, burn = fit_mean(y, X, n, v, c, log)
    if not np.isfinite(pred).all():
        raise ValueError("已凍結的均值模型測試預測失效")
    if c.kind == "price":
        log["log_price_training_unit_tests"] = stationarity(
            np.log(df.value.to_numpy()[:n])
        )
    err = y - pred
    risk, (h, q, es, dist, dp), risks = fit_risk(err[burn:], n - burn, v, c, log)
    if not np.isfinite(h).all() or min(h) <= 0:
        raise ValueError("已凍結的波動模型測試預測失效")
    z = err[burn:n] / np.sqrt(h[: n - burn])
    log["standardized_residuals"] = diagnostics(z)
    if c.advanced:
        log["additional_train_tests"] = additional_tests(y[:n], pred[:n], burn, c)
    i = np.arange(n + v, len(y))
    out = (
        df.iloc[i][["entity_id", "decision_time"]]
        .rename(columns={"decision_time": "target_time"})
        .copy()
    )
    out["decision_time"] = df.decision_time.to_numpy()[i - 1]
    out["actual"] = y[i]
    out["forecast"] = pred[i]
    out["variance"] = h[i - burn]
    out["previous_actual"] = y[i - 1]
    out["baseline"] = y[i - 1] if c.kind == "level" else np.mean(y[:n])
    out["scale_mae"] = np.mean(abs(np.diff(y[:n])))
    out["lower_quantile"] = pred[i] + q * np.sqrt(h[i - burn])
    out["lower_es"] = pred[i] + es * np.sqrt(h[i - burn])
    out["pit"] = dist.cdf((y[i] - pred[i]) / np.sqrt(h[i - burn]), dp)
    out["score"] = pred[i] - y[i - 1] if c.kind == "level" else pred[i]
    train_scores = pred[burn:n] - (y[burn - 1 : n - 1] if c.kind == "level" else 0)
    edges = np.unique(
        np.quantile(train_scores, np.arange(1, c.quantile_groups) / c.quantile_groups)
    )
    out["train_bucket"] = (
        1 + np.searchsorted(edges, out.score, side="right")
        if np.unique(train_scores).size >= c.quantile_groups
        else np.nan
    )
    log["train_score_bucket_edges"] = edges.tolist()
    out["mean_model"] = mean
    out["risk_model"] = risk
    log.update(selected_mean=mean, selected_variance=risk)
    return (
        out,
        log,
        [dict(component="mean", **r) for r in means]
        + [dict(component="variance", **r) for r in risks],
    )


# 第三部分：採用附件 Stage 8 的 HAC、stationary bootstrap、回撤、績效與截面評分函式


def bools(series: pd.Series) -> pd.Series:
    return (
        series.astype(str).str.strip().str.lower().isin({"1", "true", "yes", "y", "t"})
    )


def hac_mean(
    values: np.ndarray, holding: int, lag_override: int | None = None
) -> dict[str, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {
            "mean": np.nan,
            "standard_error": np.nan,
            "t_stat": np.nan,
            "p_one_sided": np.nan,
            "lags": np.nan,
        }
    # Andrews/Newey-West 常用 n^(2/9) 初始帶寬；重疊持有至少 h-1 階。
    lag = (
        min(n - 1, max(holding - 1, int(math.floor(4 * (n / 100) ** (2 / 9)))))
        if lag_override is None
        else min(n - 1, lag_override)
    )
    if lag < holding - 1 and n > holding:
        raise EvaluationError("HAC lags 小於持有期重疊引起的最低落後期")
    z = x - x.mean()
    v = float(z @ z / n)
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * float(z[k:] @ z[:-k] / n)
    se = math.sqrt(max(0.0, v) / n)
    t = float(x.mean() / se) if se > 1e-15 else np.nan
    return {
        "mean": float(x.mean()),
        "standard_error": se,
        "t_stat": t,
        "p_one_sided": float(stats.norm.sf(t)) if np.isfinite(t) else np.nan,
        "lags": lag,
    }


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
    return underwater, float(-min(dd)), longest, float(np.sqrt(np.mean(underwater**2)))


def performance(x: np.ndarray, a: int, config: Config) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"observations": 0}
    n = len(x)
    mean = float(x.mean())
    sd = float(np.std(x, ddof=1)) if n > 1 else np.nan
    rf = (1 + config.risk_free_rate_annual) ** (1 / a) - 1
    excess = x - rf
    down = np.minimum(excess, 0)
    downside = float(np.sqrt(np.mean(down * down)))
    dd, mdd, duration, ulcer = drawdown(x)
    q = float(np.quantile(x, 1 - config.cvar_confidence))
    tail = x[x <= q]
    cvar = -float(tail.mean()) if len(tail) else np.nan
    positive = x[x > 0]
    negative = x[x < 0]
    return {
        "observations": n,
        "mean": mean,
        "annual_arithmetic": a * mean,
        "annual_geometric": (
            float(np.prod(1 + x) ** (a / n) - 1) if (1 + x > 0).all() else np.nan
        ),
        "annual_volatility": sd * np.sqrt(a) if np.isfinite(sd) else np.nan,
        "sharpe": (
            float(np.sqrt(a) * excess.mean() / sd)
            if np.isfinite(sd) and sd > 1e-15
            else np.nan
        ),
        "sortino": (
            float(np.sqrt(a) * excess.mean() / downside) if downside > 1e-15 else np.nan
        ),
        "maximum_drawdown": mdd,
        "longest_underwater_periods": duration,
        "ulcer_index": ulcer,
        "calmar": (
            float((np.prod(1 + x) ** (a / n) - 1) / mdd)
            if np.isfinite(mdd) and mdd > 1e-15 and (1 + x > 0).all()
            else np.nan
        ),
        "var_loss": -q,
        "cvar_loss": cvar,
        "cdar_loss": (
            -float(
                np.mean(
                    np.sort(dd)[
                        : max(1, math.ceil((1 - config.cvar_confidence) * len(dd)))
                    ]
                )
            )
            if np.isfinite(dd).all()
            else np.nan
        ),
        "skew": float(stats.skew(x, bias=False)) if n > 2 and sd > 1e-15 else np.nan,
        "excess_kurtosis": (
            float(stats.kurtosis(x, bias=False)) if n > 3 and sd > 1e-15 else np.nan
        ),
        "worst_period": float(np.min(x)),
        "win_rate": float(np.mean(x > 0)),
        "payoff_ratio": (
            float(np.mean(positive) / -np.mean(negative))
            if len(positive) and len(negative)
            else np.nan
        ),
        "profit_factor": (
            float(np.sum(positive) / -np.sum(negative))
            if len(positive) and len(negative)
            else np.nan
        ),
        "omega_zero": (
            float(np.maximum(x, 0).sum() / (-np.minimum(x, 0)).sum())
            if np.any(x < 0)
            else np.nan
        ),
        "tail_ratio": (
            float(np.quantile(x, 0.95) / abs(np.quantile(x, 0.05)))
            if abs(np.quantile(x, 0.05)) > 1e-15
            else np.nan
        ),
    }


def signal(
    panel: pd.DataFrame, mode: str, config: Config
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panel = panel.copy()
    panel = panel[bools(panel["__formal_mask"])].copy()
    panel["adjusted_factor_score"] = pd.to_numeric(
        panel.adjusted_factor_score, errors="coerce"
    )
    score_names = ["adjusted_factor_score"]
    if "original_factor_score" in panel:
        panel["original_factor_score"] = pd.to_numeric(
            panel.original_factor_score, errors="coerce"
        )
        score_names.append("original_factor_score")
    records: list[dict[str, Any]] = []
    bucket: list[dict[str, Any]] = []
    slopes: list[dict[str, Any]] = []
    if mode == "panel":
        for t, g in panel.groupby("decision_time", sort=True):
            for score_name in score_names:
                z = g[[score_name, "realized_return"]].dropna()
                n = len(z)
                if (
                    n < config.min_cross_section
                    or z[score_name].nunique() < 3
                    or z.realized_return.nunique() < 3
                ):
                    records.append(
                        {
                            "decision_time": t,
                            "score_version": score_name,
                            "cross_section_n": n,
                            "pearson_ic": np.nan,
                            "rank_ic": np.nan,
                            "fama_macbeth_slope": np.nan,
                            "status": "insufficient_cross_section",
                        }
                    )
                    continue
                x = z[score_name].to_numpy(dtype=float)
                y = z.realized_return.to_numpy(dtype=float)
                pearson = float(np.corrcoef(x, y)[0, 1])
                ric = float(stats.spearmanr(x, y).statistic)
                scaled = (x - x.mean()) / np.std(x, ddof=1)
                slope = float(
                    np.mean((scaled - scaled.mean()) * (y - y.mean()))
                    / np.mean((scaled - scaled.mean()) ** 2)
                )
                records.append(
                    {
                        "decision_time": t,
                        "score_version": score_name,
                        "cross_section_n": n,
                        "pearson_ic": pearson,
                        "rank_ic": ric,
                        "fama_macbeth_slope": slope,
                        "status": "ok",
                    }
                )
                slopes.append(
                    {"decision_time": t, "score_version": score_name, "slope": slope}
                )
                groups = min(config.quantile_groups, n // 2)
                ranks = pd.Series(x, index=z.index).rank(method="first")
                q = np.floor((ranks - 1) * groups / n).astype(int).clip(0, groups - 1)
                for group_id in range(groups):
                    bucket.append(
                        {
                            "decision_time": t,
                            "score_version": score_name,
                            "quantile": group_id + 1,
                            "quantile_count": groups,
                            "mean_future_return": float(
                                z.loc[q.eq(group_id), "realized_return"].mean()
                            ),
                            "n": int(q.eq(group_id).sum()),
                        }
                    )
    else:
        # 單一標的/單一序列的橫斷面 IC 沒有定義；時間序列 IC 應跨多期計算。
        for name in score_names:
            d = panel[["decision_time", "data_split", name, "realized_return"]].dropna()
            tr = d[d.data_split.eq("train")]
            if (
                len(tr) >= config.min_time_series_train
                and tr[name].nunique() >= config.quantile_groups
            ):
                edges = np.unique(
                    np.quantile(
                        tr[name], np.linspace(0, 1, config.quantile_groups + 1)[1:-1]
                    )
                )
                for _, z in d.iterrows():
                    group = int(
                        np.searchsorted(edges, float(z[name]), side="right") + 1
                    )
                    bucket.append(
                        {
                            "decision_time": z.decision_time,
                            "score_version": name,
                            "quantile": group,
                            "quantile_count": len(edges) + 1,
                            "mean_future_return": z.realized_return,
                            "n": 1,
                            "bucket_rule": "train_only_frozen_time_series",
                        }
                    )
    return pd.DataFrame(records), pd.DataFrame(bucket), pd.DataFrame(slopes)


def rank_ic(x, y):
    return (
        stats.spearmanr(x, y).statistic
        if len(x) >= 3 and min(pd.Series(x).nunique(), pd.Series(y).nunique()) >= 2
        else np.nan
    )


def risk_coverage(hit, q):
    hit = np.asarray(hit, dtype=int)

    def ll(a, b, p):
        return xlogy(a, p) + xlogy(b, 1 - p)

    def mle(a, b):
        return ll(a, b, a / (a + b)) if a + b else 0.0

    a = hit.sum()
    uc = 2 * (mle(a, len(hit) - a) - ll(a, len(hit) - a, q))
    n00, n01, n10, n11 = np.bincount(2 * hit[:-1] + hit[1:], minlength=4)
    ind = 2 * (mle(n01, n00) + mle(n11, n10) - mle(n01 + n11, n00 + n10))
    testable = min(n00 + n01, n10 + n11) > 0
    return {
        "hits": int(a),
        "coverage": hit.mean(),
        "Kupiec_p": stats.chi2.sf(max(uc, 0), 1),
        "independence_p": stats.chi2.sf(max(ind, 0), 1) if testable else np.nan,
        "conditional_coverage_p": (
            stats.chi2.sf(max(ind + uc, 0), 2) if testable else np.nan
        ),
    }


def forecast_summary(g, c):
    e = g.actual - g.forecast
    eb = g.actual - g.baseline
    mse = np.mean(e**2)
    dm = hac_mean((eb**2 - e**2).to_numpy(), 1)
    q = 1 - c.cvar_confidence
    hit = g.actual < g.lower_quantile
    # 下尾 ES 的無條件識別矩；HAC 標準誤。分位數需同時校準。
    es_moment = g.lower_es - g.lower_quantile + (g.lower_quantile - g.actual) * hit / q
    es_test = hac_mean(es_moment.to_numpy(), 1)
    origin = g.previous_actual if c.kind == "level" else 0
    return dict(
        N=len(g),
        direction_accuracy=np.mean(
            np.sign(g.forecast - origin) == np.sign(g.actual - origin)
        ),
        RMSE=np.sqrt(mse),
        MAE=np.mean(abs(e)),
        MASE=(abs(e) / g.scale_mae.replace(0, np.nan)).mean(),
        OOS_R2=1 - mse / np.mean(eb**2) if np.mean(eb**2) > 0 else np.nan,
        DM_HAC_p_two_sided=2 * stats.norm.sf(abs(dm["t_stat"])),
        model_MSE_improvement=dm["mean"],
        QLIKE=np.mean(np.log(g.variance) + e**2 / g.variance),
        time_series_rank_ic=rank_ic(g.forecast, g.actual),
        quantile_loss=np.mean((q - hit.astype(float)) * (g.actual - g.lower_quantile)),
        PIT_KS_descriptive_p=stats.kstest(g.pit, "uniform").pvalue,
        ES_calibration_HAC_p=2 * stats.norm.sf(abs(es_test["t_stat"])),
        **risk_coverage(hit, q),
    )


def evaluate(pred, data, c):
    summaries = []
    for ent, g in pred.groupby("entity_id"):
        summaries.append(
            dict(entity_id=ent, **forecast_summary(g.sort_values("target_time"), c))
        )
    outs = {"forecast_metrics": pd.DataFrame(summaries)}
    if c.mode == "panel":
        rows = [
            {
                "decision_time": t,
                "n": len(g),
                "rank_ic": (
                    rank_ic(g.forecast, g.actual)
                    if len(g) >= c.min_cross_section
                    else np.nan
                ),
            }
            for t, g in pred.groupby("decision_time")
        ]
        outs["forecast_cross_section_ic"] = pd.DataFrame(rows)
    annual = PERIODS[c.frequency][1]
    price_types = [k for k in ("open", "close") if k in data]
    if c.kind == "return" and "close" not in price_types:
        price_types.append("period_return")
    for price_type in price_types:
        # 僅使用同一 fold 內已結束的持有期，避免跨獨立測試窗偷看／重複曝險。
        px = data.sort_values(["entity_id", "decision_time"]).copy()
        by = px.groupby("entity_id")
        if price_type == "period_return":
            px["forward_return"] = by.value.shift(-2)
        else:
            entry = by[price_type].shift(-1)
            px["forward_return"] = by[price_type].shift(-2) / entry - 1
        px["exit_time"] = by.decision_time.shift(-2)
        panel = pred.merge(
            px[["entity_id", "decision_time", "forward_return", "exit_time"]],
            on=["entity_id", "decision_time"],
            validate="one_to_one",
        )
        panel = panel[
            panel.exit_time <= panel.groupby("fold_id").target_time.transform("max")
        ].copy()
        panel["realized_return"] = panel.forward_return
        panel["adjusted_factor_score"] = panel.score
        panel["__formal_mask"] = True
        panel["data_split"] = "test"
        ic, buckets, slopes = signal(panel, c.mode, c)
        if c.mode != "panel":
            buckets = (
                panel.groupby(["fold_id", "train_bucket"])
                .realized_return.agg(["size", "mean"])
                .reset_index()
            )
        periods = []
        ledgers = []
        for fold, sub in panel.groupby("fold_id"):
            old = pd.Series(dtype=float)
            for t, g in sub.groupby("decision_time", sort=True):
                g = g.set_index("entity_id").copy()
                score = g.score
                if c.mode == "panel":
                    ranks = score.rank(method="average")
                    raw = ranks - ranks.mean()
                    w = (
                        raw / raw.abs().sum()
                        if raw.abs().sum() and len(g) >= c.min_cross_section
                        else raw * 0
                    )
                else:
                    w = np.sign(score)
                delta = w.subtract(old.reindex(w.index, fill_value=0.0))
                if (g.realized_return.isna() & (w != 0)).any():
                    raise ValueError(f"{t} {price_type} 有曝險但報酬缺失")
                # 交易成本依漂移後權重計算。最後一期收盤清倉亦計費。
                gross = (w * g.realized_return.fillna(0)).sum()
                turnover = delta.abs().sum()
                borrow = (-w.clip(upper=0)).sum() * c.borrow_bps_per_period / 1e4
                cost = turnover * c.cost_bps / 1e4 + borrow
                if t == sub.decision_time.max():
                    liquidation = (w * (1 + g.realized_return.fillna(0))).abs().sum()
                    turnover += liquidation
                    cost += liquidation * c.cost_bps / 1e4
                net = gross - cost
                if net <= -1:
                    raise ValueError("組合淨值耗盡")
                old = w * (1 + g.realized_return.fillna(0)) / (1 + net)
                market = (
                    g.realized_return.mean()
                    if g.realized_return.notna().all()
                    else np.nan
                )
                periods.append(
                    dict(
                        equal_weight_benchmark=market,
                        fold_id=fold,
                        decision_time=t,
                        exit_time=g.exit_time.iloc[0],
                        gross=gross,
                        net=net,
                        turnover=turnover,
                        cost=cost,
                        borrow=borrow,
                    )
                )
                ledgers.append(g.assign(weight=w, trade_delta=delta).reset_index())
        p = pd.DataFrame(periods)
        if p.empty:
            continue
        if c.mode == "panel":
            seq = ic.rank_ic.dropna().to_numpy() if not ic.empty else np.array([])
            ic_est = hac_mean(seq, 1)
        else:
            ic_est = {
                "mean": rank_ic(panel.score, panel.realized_return),
                "t_stat": np.nan,
            }
        ic_draws = []
        rng = np.random.default_rng(c.seed)
        length = len(seq) if c.mode == "panel" else len(panel)
        if length >= 3:
            for _ in range(c.bootstrap_reps):
                ids = stationary_indices(length, min(c.block_length, length), rng)
                if c.mode == "panel":
                    ic_draws.append(np.mean(seq[ids]))
                else:
                    pairs = panel.iloc[ids][["score", "realized_return"]].dropna()
                    ic_draws.append(rank_ic(pairs.score, pairs.realized_return))
        valid = np.asarray(ic_draws)
        valid = valid[np.isfinite(valid)]
        ci = (
            np.quantile(valid, [0.025, 0.975])
            if len(valid) >= c.bootstrap_reps // 2
            else [np.nan, np.nan]
        )
        summ = []
        for cost_mult in (0.5, 1.0, 1.5, 2.0):
            # 對同一組已模擬交易量做成本敏感度分析。
            ret = (p.gross - cost_mult * p.cost).to_numpy()
            rng = np.random.default_rng(c.seed)
            means = [
                np.mean(
                    ret[
                        stationary_indices(len(ret), min(c.block_length, len(ret)), rng)
                    ]
                )
                for _ in range(c.bootstrap_reps)
            ]
            summ.append(
                dict(
                    cost_multiplier=cost_mult,
                    mean_turnover=p.turnover.mean(),
                    mean_cost=p.cost.mean() * cost_mult,
                    mean_ci_low=np.quantile(means, 0.025),
                    mean_ci_high=np.quantile(means, 0.975),
                    mean_rank_ic=ic_est["mean"],
                    rank_ic_ci_low=ci[0],
                    rank_ic_ci_high=ci[1],
                    paired_excess_mean=(ret - p.equal_weight_benchmark).mean(),
                    net_mean_HAC_p=hac_mean(ret, 1)["p_one_sided"],
                    **performance(ret, annual, c),
                )
            )
        for name, frame in {
            "trades": pd.concat(ledgers),
            "periods": p,
            "metrics": pd.DataFrame(summ),
            "ic": ic,
            "buckets": buckets,
            "slopes": slopes,
        }.items():
            if not frame.empty:
                outs[f"{price_type}_{name}"] = frame
    return outs


def write_json(path, obj):
    def convert(val):
        if isinstance(val, dict):
            return {str(k): convert(v) for k, v in val.items()}
        if isinstance(val, (tuple, list, np.ndarray)):
            return [convert(v) for v in val]
        if isinstance(val, (float, np.floating)):
            return float(val) if np.isfinite(val) else None
        if isinstance(val, np.generic):
            return val.item()
        return val

    path.write_text(
        json.dumps(
            convert(obj), ensure_ascii=False, indent=2, allow_nan=False, default=str
        ),
        encoding="utf-8",
    )


def run(c):
    data, audit = clean(c)
    # 代碼、輸入、公用日曆與設定共同決定存檔點身份。
    h = hashlib.sha256(json.dumps(asdict(c), sort_keys=True).encode())
    for path in [__file__, c.input] + ([c.calendar] if c.calendar else []):
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    dest = Path(c.output) / h.hexdigest()[:20]
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "cleaning_audit.json", audit)
    write_json(dest / "config.json", asdict(c))
    data.to_csv(dest / "canonical_panel.csv.gz", index=False)
    dates = data.decision_time.drop_duplicates().sort_values().tolist()
    offset = int(c.kind == "price")
    preds = []
    width = c.train + c.validation + c.test
    for fold, start in enumerate(range(offset, len(dates) - width + 1, c.step), 1):
        unit = data[data.decision_time.isin(dates[start : start + width])]
        fold_dir = dest / f"fold_{fold:03}"
        fold_dir.mkdir(exist_ok=True)
        count_before = len(preds)
        for ent, g in unit.groupby("entity_id", sort=True):
            root = fold_dir / hashlib.sha256(str(ent).encode()).hexdigest()[:16]
            root.mkdir(exist_ok=True)
            checkpoint = root / "complete.json"
            files = ["predictions.csv", "diagnostics.json", "candidates.csv"]

            def dig(name):
                return hashlib.sha256((root / name).read_bytes()).hexdigest()

            if checkpoint.exists():
                hashes = json.loads(checkpoint.read_text())
                if any(
                    not (root / f).exists() or dig(f) != hashes.get(f) for f in files
                ):
                    raise ValueError(f"存檔點損壞 {root}")
                p = pd.read_csv(
                    root / files[0],
                    dtype={"entity_id": str},
                    parse_dates=["decision_time", "target_time"],
                )
            else:
                g = g.sort_values("decision_time")
                if c.mode == "panel":
                    fitting = g.iloc[: c.train + c.validation]
                    cols = ["y", *g.filter(regex=r"^x_\d+$").columns]
                    if (
                        fitting[cols].isna().any().any()
                        or fitting.y.iloc[: c.train].nunique() < 2
                    ):
                        write_json(
                            root / "excluded.json",
                            dict(
                                entity_id=ent,
                                reason="訓練或驗證歷史不足，或訓練目標為常數",
                            ),
                        )
                        continue
                with warnings.catch_warnings(record=True) as notices:
                    warnings.simplefilter("always")
                    try:
                        p, log, records = fit_fold(g, c.train, c.validation, c)
                    except Exception as exc:
                        raise ValueError(f"fold {fold}, entity {ent}: {exc}") from exc
                log.update(
                    entity_id=ent,
                    train_end=g.decision_time.iloc[c.train - 1],
                    validation_end=g.decision_time.iloc[c.train + c.validation - 1],
                    warnings=sorted({str(w.message) for w in notices}),
                )
                if c.plots:
                    import matplotlib.pyplot as plt

                    fig, axes = plt.subplots(
                        2, 2, figsize=(10, 6), layout="constrained"
                    )
                    axes[0, 0].plot(
                        g.decision_time.iloc[: c.train], g.y.iloc[: c.train]
                    )
                    axes[0, 0].set_title("Training series")
                    axes[0, 1].stem(log["acf"])
                    axes[0, 1].set_title("Training ACF")
                    axes[1, 0].stem(log["pacf"])
                    axes[1, 0].set_title("Training PACF")
                    z = (p.actual - p.forecast) / np.sqrt(p.variance)
                    stats.probplot(z, plot=axes[1, 1])
                    axes[1, 1].set_title("Test innovations vs normal")
                    fig.savefig(root / "diagnostic_plots.png", dpi=150)
                    plt.close(fig)
                p["fold_id"] = fold
                p.to_csv(root / files[0], index=False)
                write_json(root / files[1], log)
                pd.DataFrame(records).to_csv(root / files[2], index=False)
                temp = root / "complete.tmp"
                write_json(temp, {f: dig(f) for f in files})
                os.replace(temp, checkpoint)
            preds.append(p)
        if len(preds) == count_before:
            raise ValueError(f"fold {fold} 無合格標的；見 excluded.json")
    if not preds:
        raise ValueError(f"可用日期 {len(dates)}，首折至少需 {width+offset} 期")
    pred = pd.concat(preds, ignore_index=True)
    pred.to_csv(dest / "test_predictions.csv", index=False)
    pred.groupby(
        ["fold_id", "entity_id", "mean_model", "risk_model"], as_index=False
    ).agg(
        first_test=("target_time", "min"),
        last_test=("target_time", "max"),
        n_test=("actual", "size"),
    ).to_csv(
        dest / "selected_models.csv", index=False
    )
    evaluated = evaluate(pred, data, c)
    # 同一預先指定成本下，跨進場版本調整正平均報酬的多重檢定。
    primary = [
        (k, f.loc[f.cost_multiplier.eq(1), "net_mean_HAC_p"].iloc[0])
        for k, f in evaluated.items()
        if "net_mean_HAC_p" in f
    ]
    valid = [(k, pv) for k, pv in primary if np.isfinite(pv)]
    if valid:
        from statsmodels.stats.multitest import multipletests

        adjusted = multipletests([pv for k, pv in valid], method="fdr_by")[1]
        for (k, _), pv in zip(valid, adjusted):
            evaluated[k].loc[evaluated[k].cost_multiplier.eq(1), "net_mean_BY_q"] = pv
    for name, frame in evaluated.items():
        frame.to_csv(dest / f"{name}.csv", index=False)
    return dest


def demo(root, mode):
    rng = np.random.default_rng(47)
    frames = []
    for j in range(6 if mode == "panel" else 1):
        r = rng.normal(0, 0.015, 96)
        for t in range(1, len(r)):
            r[t] += 0.25 * r[t - 1]
        close = 100 * np.exp(np.cumsum(r))
        frames.append(
            pd.DataFrame(
                dict(
                    date=pd.date_range(
                        "2014-01-31", periods=len(r), freq=pd.offsets.MonthEnd()
                    ),
                    entity_id=f"A{j}",
                    value=close,
                    open=close * np.exp(rng.normal(0, 0.001, len(r))),
                )
            )
        )
    root.mkdir(parents=True, exist_ok=True)
    source = root / "synthetic.csv"
    pd.concat(frames).to_csv(source, index=False)
    return run(
        Config(
            input=str(source),
            output=str(root / "results"),
            mode=mode,
            kind="price",
            open="open",
            advanced=False,
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", type=Path)
    group.add_argument("--init-config", type=Path)
    group.add_argument("--demo", action="store_true")
    parser.add_argument(
        "--mode",
        choices=("panel", "single_entity", "single_series"),
        default="single_series",
        help="合成案例模式",
    )
    args = parser.parse_args()
    if args.init_config:
        if args.init_config.exists():
            raise FileExistsError(args.init_config)
        write_json(args.init_config, asdict(Config()))
    elif args.demo:
        print(demo(Path(tempfile.mkdtemp(prefix="ts_demo_", dir=".")), args.mode))
    else:
        c = Config(**json.loads(args.config.read_text(encoding="utf-8-sig")))
        for key in ("input", "output", "calendar"):
            val = getattr(c, key)
            if val:
                setattr(c, key, str((args.config.parent / val).resolve()))
        print(run(c))


if __name__ == "__main__":
    main()
