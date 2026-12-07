"""Standard PCA/IPCA-ALS and validation-selected nonlinear benchmark, not private selection rules."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor


def fit_pca(train,test,k):
    sc=StandardScaler().fit(train);model=PCA(n_components=k,random_state=42).fit(sc.transform(train))
    return model.transform(sc.transform(train)),model.transform(sc.transform(test)),model.explained_variance_ratio_


def ipca_als(z,r,k=2,iterations=100,ridge=1e-6,seed=42):
    """Balanced panel z[T,N,L], r[T,N]. Standard r_it=z_it' Gamma f_t+e_it.
    Fits training panel only. Factors are contemporaneous latent estimates, not forecasts.
    """
    z=np.asarray(z,float);r=np.asarray(r,float)
    if z.ndim!=3 or r.shape!=z.shape[:2] or not np.isfinite(z).all() or not np.isfinite(r).all() or not 0<k<=min(z.shape) or iterations<1 or ridge<=0:raise ValueError('Invalid balanced panel')
    T,N,L=z.shape;G=np.linalg.qr(np.random.default_rng(seed).normal(size=(L,k)))[0];history=[]
    for _ in range(iterations):
        F=np.stack([np.linalg.solve((Z@G).T@(Z@G)+ridge*np.eye(k),(Z@G).T@y) for Z,y in zip(z,r)])
        design=np.einsum('tnl,tk->tnlk',z,F).reshape(T*N,L*k)
        raw=np.linalg.solve(design.T@design+ridge*np.eye(L*k),design.T@r.reshape(-1)).reshape(L,k)
        G,R=np.linalg.qr(raw);F=F@R.T # preserve product Gamma f after orthogonalization
        fit=np.einsum('tnl,lk,tk->tn',z,G,F);mse=float(np.mean((r-fit)**2));history.append(mse)
        if len(history)>1 and abs(history[-1]-history[-2])<1e-10:break
    return G,F,np.array(history)


def ml_compare(z,y,train_end,val_end):
    """Flatten only after splitting by decision time. Label y[t] known by t+1.
    Purge one decision at each selection boundary; no test-driven tuning.
    """
    z=np.asarray(z,float);y=np.asarray(y,float)
    if z.ndim!=3 or y.shape!=z.shape[:2] or not (2<train_end<val_end-1<len(z)-1):raise ValueError('Invalid split')
    def xy(a,b):return z[a:b].reshape(-1,z.shape[-1]),y[a:b].reshape(-1)
    Xtr,Ytr=xy(0,train_end-1);Xv,Yv=xy(train_end,val_end-1);Xte,Yte=xy(val_end,len(z))
    models=[('ridge',Ridge(alpha=1.)),('xgb_depth2',XGBRegressor(n_estimators=60,max_depth=2,learning_rate=.05,n_jobs=1,random_state=42)),('xgb_depth3',XGBRegressor(n_estimators=60,max_depth=3,learning_rate=.05,n_jobs=1,random_state=42))]
    rec=[];fitted={}
    for name,model in models:
        model.fit(Xtr,Ytr);p=model.predict(Xv);rec.append({'model':name,'validation_mse':float(np.mean((Yv-p)**2))});fitted[name]=model
    table=pd.DataFrame(rec).sort_values('validation_mse');best=table.model.iloc[0];linear=fitted['ridge'].predict(Xte);selected=fitted[best].predict(Xte)
    result=pd.DataFrame({'actual':Yte,'ridge':linear,'selected':selected});return table,best,result
