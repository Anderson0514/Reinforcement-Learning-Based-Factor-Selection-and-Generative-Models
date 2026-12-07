import numpy as np
from src.research import reinforce_bandit,markov_transition,cvar_portfolio

def test_policy():
    h=reinforce_bandit([-.2,.5,0],steps=500)
    assert np.allclose(h.sum(axis=1),1) and h[-1,1]>h[0,1]

def test_markov_and_cvar():
    P=markov_transition(np.array([0,0,1,1,0]),2)
    assert np.allclose(P.sum(axis=1),1) and (P>0).all()
    r=np.array([[-.1,.01],[-.2,.01],[.05,.01],[.02,.01]])
    w,v=cvar_portfolio(r,confidence=.75)
    assert np.isclose(w.sum(),1) and (w>=0).all() and w[1]>.99 and np.isclose(v,-.01)
