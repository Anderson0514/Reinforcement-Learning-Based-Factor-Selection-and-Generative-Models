"""Public demonstration. Decision t, execution t+1, exit t+2 at same price type."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from src.statistics import drawdown, hac_mean, stationary_indices


def safe_corr(a,b):
    if len(a)<3 or np.std(a)==0 or np.std(b)==0:return np.nan
    return float(spearmanr(a,b).statistic)


def evaluate(prices, scores, mode='panel', train=60, validation=20, test=20, cost_bps=5, execution='open'):
    """Fixed universe and complete synthetic prices. Each fold starts and ends flat."""
    if mode not in ('panel','single_entity','single_series') or execution not in ('open','close'):
        raise ValueError('Unknown mode or execution')
    if min(train,validation,test)<4 or cost_bps<0:raise ValueError('Invalid settings')
    if not scores.index.is_unique or not scores.index.is_monotonic_increasing or not scores.columns.is_unique:
        raise ValueError('Invalid score axes')
    if not np.isfinite(scores.to_numpy()).all():raise ValueError('Nonfinite scores')
    if mode=='single_series':
        y=prices[execution]
        if not y.index.equals(scores.index) or not y.columns.equals(scores.columns) or y.shape[1]!=1 or not np.isfinite(y.to_numpy()).all():raise ValueError('Expected aligned complete series')
        return forecast_only(y.iloc[:,0],scores.iloc[:,0],train,validation,test)
    p=prices[execution]
    if not p.index.equals(scores.index) or not p.columns.equals(scores.columns) or not np.isfinite(p.to_numpy()).all() or (p<=0).any().any():raise ValueError('Prices must be aligned and positive')
    if (mode=='panel' and p.shape[1]<3) or (mode=='single_entity' and p.shape[1]!=1):raise ValueError('Mode geometry')
    r=p.shift(-2)/p.shift(-1)-1
    n=len(p);rows=[];c=cost_bps/10000
    for start in range(0,n-train-validation-test-1,test):
        a=start+train;b=a+validation;end=b+test
        # Purge the last two validation decision dates: their outcomes cross test boundary.
        val=range(a,b-2)
        center=scores.iloc[start:a,0].median() if mode=='single_entity' else 0
        if mode=='panel':
            metric=np.nanmean([safe_corr(scores.iloc[t],r.iloc[t]) for t in val])
        else:
            metric=safe_corr(scores.iloc[list(val),0],r.iloc[list(val),0])
        direction=-1 if np.isfinite(metric) and metric<0 else 1
        previous=np.zeros(p.shape[1]);fold_rows=[]
        for t in range(b,end):
            s=direction*(scores.iloc[t].to_numpy()-center)
            if mode=='panel':
                w=pd.Series(s).rank(method='average').to_numpy();w=w-w.mean();w=w/np.abs(w).sum() if np.abs(w).sum()>0 else np.zeros_like(w)
            else:w=np.sign(s)
            actual=r.iloc[t].to_numpy();turnover=float(np.abs(w-previous).sum());gross=float(w@actual);cost=c*turnover;net=gross-cost
            if 1+net<=0:raise ValueError('Nonpositive wealth')
            previous=w*(1+actual)/(1+net)
            liquidation=0.0
            if t==end-1:
                liquidation=c*float(np.abs(previous).sum())*(1+net);net-=liquidation
                if 1+net<=0:raise ValueError('Nonpositive wealth after liquidation')
            fold_rows.append({'fold':start,'decision_time':p.index[t],'entry_time':p.index[t+1],'exit_time':p.index[t+2], 'direction':direction,'gross':gross,'net':net,'cost':cost+liquidation,'turnover':turnover,'liquidation_turnover':float(np.abs(previous).sum()) if t==end-1 else 0.,'rank_ic':safe_corr(scores.iloc[t]*direction,actual) if mode=='panel' else np.nan,'directed_score':float(s[0]) if mode=='single_entity' else np.nan,'realized_return':float(actual[0]) if mode=='single_entity' else np.nan})
        rows.extend(fold_rows)
    if not rows:raise ValueError('Insufficient history')
    return pd.DataFrame(rows)


def forecast_only(y, scores, train, validation, test):
    rows=[]
    for start in range(0,len(y)-train-validation-test,test):
        a=start+train;b=a+validation
        # Forecast next observation, direction chosen on validation only (boundary purged).
        target=y.shift(-1);v=safe_corr(scores.iloc[a:b-1],target.iloc[a:b-1]);direction=-1 if np.isfinite(v) and v<0 else 1
        for t in range(b,b+test):rows.append({'fold':start,'decision_time':y.index[t],'target_time':y.index[t+1],'direction':direction,'directed_score':direction*scores.iloc[t],'actual':target.iloc[t]})
    if not rows:raise ValueError('Insufficient history')
    return pd.DataFrame(rows)


def summarize(frame, annualization=252, seed=42):
    if 'net' not in frame:
        return {'observations':len(frame),'temporal_rank_correlation':safe_corr(frame.directed_score,frame.actual)}
    x=frame.net.to_numpy();sd=x.std(ddof=1);_,mdd,_,_=drawdown(x)
    rng=np.random.default_rng(seed);boot=np.array([x[stationary_indices(len(x),5,rng)].mean() for _ in range(500)])
    return {'observations':len(x),'net_sharpe':float(np.sqrt(annualization)*x.mean()/sd) if sd>0 else np.nan,'gross_sharpe':float(np.sqrt(annualization)*frame.gross.mean()/frame.gross.std(ddof=1)) if frame.gross.std(ddof=1)>0 else np.nan,'max_drawdown':mdd,'mean_net':float(x.mean()),'mean_cost':float(frame.cost.mean()),'mean_rank_ic':float(frame.rank_ic.mean()),'temporal_rank_correlation':safe_corr(frame.directed_score,frame.realized_return) if frame.directed_score.notna().all() else np.nan,'hac_p_one_sided':hac_mean(x,1)['p_one_sided'],'mean_ci_low':float(np.quantile(boot,.05)),'mean_ci_high':float(np.quantile(boot,.95))}
