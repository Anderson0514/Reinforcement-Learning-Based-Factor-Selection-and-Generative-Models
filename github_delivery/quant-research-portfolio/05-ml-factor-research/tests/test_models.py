import numpy as np
from src.models import ipca_als,fit_pca,ml_compare

def test_ipca_dimensions_and_reconstruction():
    rng=np.random.default_rng(2);z=rng.normal(size=(20,12,4));g=rng.normal(size=(4,2));f=rng.normal(size=(20,2));r=np.einsum('tnl,lk,tk->tn',z,g,f)
    G,F,h=ipca_als(z,r,iterations=200)
    assert G.shape==(4,2) and F.shape==(20,2)
    assert np.allclose(G.T@G,np.eye(2)) and h[-1]<1e-5

def test_pca_train_only():
    rng=np.random.default_rng(2);a=rng.normal(size=(30,4));b=rng.normal(size=(10,4))
    x,_,v=fit_pca(a,b,2);y,_,w=fit_pca(a,b+1000,2)
    assert np.allclose(x,y) and np.allclose(v,w)

def test_ml_selection_invariant_to_test_labels():
    rng=np.random.default_rng(3);z=rng.normal(size=(20,8,3));y=z[:,:,0]**2
    a,n,p=ml_compare(z,y,10,15);y[15:]+=1000;b,m,q=ml_compare(z,y,10,15)
    assert n==m and np.allclose(a.validation_mse,b.validation_mse) and np.allclose(p.selected,q.selected)
