"""Generate a fictional OHLCV workbook; never interpret it as market evidence."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def make(path, seed=2026, days=280, assets=16):
    rng=np.random.default_rng(seed)
    idx=pd.bdate_range('2020-01-01',periods=days)
    cols=[f'SYN{i:03d}' for i in range(assets)]
    returns=rng.normal(0,0.012,(days,assets))
    close=100*np.exp(np.cumsum(returns,axis=0)); op=close*np.exp(rng.normal(0,.004,close.shape))
    high=np.maximum(close,op)*(1+rng.uniform(0,.01,close.shape)); low=np.minimum(close,op)*(1-rng.uniform(0,.01,close.shape))
    vol=rng.integers(1000,100000,close.shape)
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with pd.ExcelWriter(path,engine='openpyxl') as w:
        for name,values in zip(['OPEN','HIGH','LOW','CLOSE','VOLUME'],[op,high,low,close,vol]):
            pd.DataFrame(values,index=idx,columns=cols).to_excel(w,sheet_name=name)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='data/synthetic.xlsx'); p.add_argument('--days',type=int,default=280); p.add_argument('--assets',type=int,default=16); a=p.parse_args(); make(a.out,days=a.days,assets=a.assets)
