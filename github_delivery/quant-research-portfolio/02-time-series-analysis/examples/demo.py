from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.baseline import walk_forward

if __name__=='__main__':
    rng=np.random.default_rng(42);y=np.zeros(114)
    for t in range(1,len(y)): y[t]=.65*y[t-1]+rng.normal()
    pd.DataFrame({'time':range(len(y)),'value':y}).to_csv('examples/synthetic_series.csv',index=False)
    pred,sel=walk_forward(y)
    out=Path('results');out.mkdir(exist_ok=True)
    pred.to_csv(out/'test_predictions.csv',index=False);sel.to_csv(out/'model_selection.csv',index=False)
    pd.DataFrame([{'model_rmse':np.sqrt(np.mean((pred.actual-pred.prediction)**2)), 'naive_rmse':np.sqrt(np.mean((pred.actual-pred.naive)**2))}]).to_csv(out/'metrics.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,3));ax.plot(pred.time,pred.actual,label='Actual');ax.plot(pred.time,pred.prediction,label='Forecast');ax.set(title='Synthetic AR series: out-of-sample forecasts',xlabel='Time index');ax.legend();fig.tight_layout();fig.savefig(out/'forecast.png',dpi=150);plt.close(fig)
