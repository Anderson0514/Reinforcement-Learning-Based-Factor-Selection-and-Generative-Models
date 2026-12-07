from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.models import fit_pca,ipca_als,ml_compare

if __name__=='__main__':
    rng=np.random.default_rng(42);T,N,L=90,24,6;z=rng.normal(size=(T,N,L));G=rng.normal(size=(L,2));F=rng.normal(size=(T,2));r=np.einsum('tnl,lk,tk->tn',z,G,F)+rng.normal(0,.2,(T,N))
    g,f,h=ipca_als(z[:50],r[:50]);_,_,variance=fit_pca(z[:50].reshape(-1,L),z[65:].reshape(-1,L),3)
    # Independent synthetic nonlinear target, not a discovered market factor.
    y=z[:,:,0]*z[:,:,1]+.5*(z[:,:,2]>0)+rng.normal(0,.5,(T,N))
    table,best,pred=ml_compare(z,y,50,65);out=Path('results');out.mkdir(exist_ok=True)
    table.to_csv(out/'validation_models.csv',index=False);pred.to_csv(out/'test_predictions.csv',index=False);pd.DataFrame({'iteration':range(1,len(h)+1),'train_mse':h}).to_csv(out/'ipca_train_convergence.csv',index=False)
    pd.DataFrame([{'selected':best,'selected_test_mse':np.mean((pred.actual-pred.selected)**2),'ridge_test_mse':np.mean((pred.actual-pred.ridge)**2),'pca_train_variance_3':variance.sum(),'ipca_train_mse':h[-1]}]).to_csv(out/'metrics.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,3));ax.plot(range(1,len(h)+1),h);ax.set(title='Standard IPCA ALS: synthetic training reconstruction',xlabel='Iteration',ylabel='MSE');fig.tight_layout();fig.savefig(out/'ipca_convergence.png',dpi=150);plt.close(fig)
