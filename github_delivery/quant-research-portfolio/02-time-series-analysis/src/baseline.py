"""Chronological AR/ARIMA baseline; validation selects order, test only forecasts."""
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller,kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
import warnings


def walk_forward(y, train=60, validation=18, test=12, orders=((0,0,0),(1,0,0),(2,0,0),(0,1,1))):
    y=np.asarray(y,float)
    if not np.isfinite(y).all() or min(train,validation,test)<2 or len(y)<train+validation+test or not orders:
        raise ValueError('Invalid series or window')
    results=[];selection=[]
    for start in range(0,len(y)-train-validation-test+1,test):
        a=start+train;b=a+validation;c=b+test
        scores=[]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for order in orders:
                try:
                    model=ARIMA(y[start:a],order=order).fit()
                    if not model.mle_retvals.get('converged',True): continue
                    errors=[]
                    for i in range(a,b):
                        errors.append((y[i]-float(model.forecast()[0]))**2)
                        model=model.append([y[i]],refit=False)
                    scores.append((float(np.mean(errors)),order))
                except (ValueError, np.linalg.LinAlgError):
                    continue
            if not scores: raise RuntimeError('No valid candidate')
            mse,order=min(scores,key=lambda x:(x[0],sum(x[1]),x[1]))
            model=ARIMA(y[start:b],order=order).fit()
            if not model.mle_retvals.get('converged',True): raise RuntimeError('Selected model did not converge on refit')
            resid=np.asarray(model.resid)[max(1,order[1]):]
            selection.append({'fold':start,'order':str(order),'validation_mse':mse,
                              'adf_p_train':adfuller(y[start:a])[1], 'kpss_p_train':kpss(y[start:a],nlags='auto')[1],
                              'ljung_box_p_refit':float(acorr_ljungbox(resid,lags=[min(10,len(resid)//5)],return_df=True).lb_pvalue.iloc[0])})
            for i in range(b,c):
                prediction=float(model.forecast()[0]);results.append({'fold':start,'time':i,'prediction':prediction,'actual':y[i],'naive':y[i-1]})
                model=model.append([y[i]],refit=False)
    return pd.DataFrame(results),pd.DataFrame(selection)
