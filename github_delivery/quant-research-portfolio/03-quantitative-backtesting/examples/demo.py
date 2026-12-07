from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.backtest import evaluate,summarize

if __name__=='__main__':
    rng=np.random.default_rng(22);dates=pd.bdate_range('2024-01-01',periods=162);cols=[f'SYN{i}' for i in range(8)]
    score=rng.normal(size=(len(dates),len(cols)))
    # Artificial dependence by construction; not an empirical market finding.
    r=rng.normal(0,.012,size=score.shape);r[2:]+=.0015*score[:-2]
    close=pd.DataFrame(100*np.cumprod(1+r,axis=0),index=dates,columns=cols)
    op=close*np.exp(rng.normal(0,.001,size=score.shape));s=pd.DataFrame(score,index=dates,columns=cols)
    out=Path('results');out.mkdir(exist_ok=True);rows=[];fig,ax=plt.subplots(figsize=(8,3))
    for mode in ('panel','single_entity','single_series'):
        cc=cols if mode=='panel' else cols[:1]
        for execution in (('open','close') if mode!='single_series' else ('close',)):
            p={'open':op[cc],'close':close[cc]} if mode!='single_series' else {'close':pd.DataFrame({'SYN0':r[:,0]},index=dates)}
            f=evaluate(p,s[cc],mode=mode,execution=execution);f.to_csv(out/f'{mode}_{execution}.csv',index=False)
            rows.append({'mode':mode,'execution':execution,**summarize(f)})
            if mode=='panel':ax.plot(pd.to_datetime(f.exit_time), (1+f.net).cumprod(),label=execution)
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    ax.set(title='Synthetic panel: net wealth, independent execution variants',ylabel='Wealth');ax.legend();fig.autofmt_xdate();fig.tight_layout();fig.savefig(out/'wealth.png',dpi=150);plt.close(fig)
