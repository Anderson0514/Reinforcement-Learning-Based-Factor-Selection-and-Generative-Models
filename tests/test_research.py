import numpy as np
import pandas as pd
import pytest
from factor_research import generation as g, screening as s, portfolio as p


def panel(n=8,m=4):
    return pd.DataFrame(np.arange(n*m,dtype=float).reshape(n,m)+1,
                        index=pd.bdate_range('2020-01-01',periods=n), columns=[f'S{i}' for i in range(m)])

@pytest.mark.parametrize('module',[g,s])
def test_broadcast_is_label_aligned(module):
    x=panel(); t=pd.Series(np.arange(len(x)),index=x.index)
    assert np.array_equal(module._broadcast_like(t,x).iloc[:,0],t)
    a=pd.Series([4,3,2,1],index=x.columns)
    assert np.array_equal(module._broadcast_like(a,x).iloc[0],a)
    with pytest.raises(ValueError): module._broadcast_like(pd.Series([99]),x)

@pytest.mark.parametrize('module',[g,s])
def test_rolling_is_causal(module):
    x=panel(); y=x.copy(); y.iloc[5:]*=100
    for op in (module.MEAN,module.PROD,module.DELAY,module.STD):
        pd.testing.assert_frame_equal(op(x,3).iloc[:5],op(y,3).iloc[:5])


def test_registry_and_mask():
    assert len(s._ALPHA_FUNCS)==292
    assert len(s.PLACEHOLDER_IDS)==162
    assert g.OP_DIM==74
    pol=g.DualLogitPolicy(2,4,g.OP_DIM,seed=1)
    for _ in range(50):
        a=pol.act(0,False)
        assert not g.OP_IS_BINARY[a['op_id']]
        assert a['p_op'][g.OP_IS_BINARY].sum()==0
        assert abs(a['p_op'].sum()-1)<1e-12


def test_rank_ic_and_missing():
    x=panel(20,12); assert g._reward_rank_ic(x,x)==pytest.approx(1.)
    x.iloc[1:]=np.nan
    assert np.isnan(g._reward_rank_ic(x,x))


def test_test_labels_do_not_change_candidate_selection(monkeypatch):
    rng=np.random.default_rng(4); x=panel(50,12); x.iloc[:,:]=rng.normal(size=x.shape)
    y=x.copy(); y.iloc[-1]=np.nan
    # Restrict action universe to a single causal identity for a fast deterministic isolation test.
    monkeypatch.setattr(g,'OP_ACTIONS',[dict(name='id',arity='unary',fn=lambda x:x)])
    monkeypatch.setattr(g,'OP_DIM',1); monkeypatch.setattr(g,'OP_IS_UNARY',np.array([True])); monkeypatch.setattr(g,'OP_IS_BINARY',np.array([False]))
    kw=dict(episodes=4,max_depth=1,min_depth=1,top_k=1,seed=2,lr=.05,temperature=1.,baseline_beta=.9)
    _,a=g.train_dual_logit_generator({'a':x},y,**kw)
    y.iloc[39:]=-y.iloc[39:]
    _,b=g.train_dual_logit_generator({'a':x},y,**kw)
    assert a[0]['steps']==b[0]['steps'] and a[0]['train_ic']==b[0]['train_ic'] and a[0]['validation_ic']==b[0]['validation_ic']
    assert a[0]['test_ic']!=b[0]['test_ic']


def test_dual_multiplier_increases_on_violation():
    policy=s.DirichletPolicy(np.zeros(2),seed=1); agent=s.PAC_PPO_CVaR_Agent(policy,optim_epochs=1,cvar_floor=0.)
    X=np.ones((3,2,2)); r=np.full((3,2),-.01); b=np.zeros(3)
    batch=agent.collect_batch(X,r,b); agent.optimize_on_batch(batch)
    assert agent.lam>0


def test_portfolio_bounds_and_neutrality(monkeypatch):
    monkeypatch.setattr(p,'cp',None)
    r=panel(22,4)*.0001; f={'x':r*10}
    w=p.solve_cvx_one_step(r,f,['x'],ls_bound=.2,max_gross=.6,market_neutral=True,w_prev=np.zeros(4))
    assert abs(w.sum())<1e-8 and w.abs().max()<=.20000001 and w.abs().sum()<=.60000001


def test_zero_risk_solution_remains_zero(monkeypatch):
    monkeypatch.setattr(p,'cp',None)
    r=panel(22,4)*0; r.iloc[::2]=.1; r.iloc[1::2]=-.1
    w=p.solve_cvx_one_step(r,{},[],market_neutral=False,fac_obj_weight=0,w_prev=np.zeros(4))
    assert w.abs().sum()<1e-8


def test_cost_and_weight_carry_forward():
    x=panel(5,2)*0; w=pd.DataFrame([[.5,-.5]],index=x.index[:1],columns=x.columns)
    got=p.compute_strategy_returns_tw_cost(x,w,10,20,0)
    assert got.iloc[0]==0 and got.iloc[1]==pytest.approx(-.002)
    assert (got.iloc[2:]==0).all()


@pytest.mark.skipif(p.cp is None,reason='CVXPY not installed in validation environment')
def test_cvxpy_backend_objective(monkeypatch):
    r=panel(22,4)*.0001; f={'x':r*10}
    kw=dict(ls_bound=.2,max_gross=.6,market_neutral=True,w_prev=np.zeros(4))
    a=p.solve_cvx_one_step(r,f,['x'],**kw)
    monkeypatch.setattr(p,'cp',None)
    b=p.solve_cvx_one_step(r,f,['x'],**kw)
    assert np.allclose(a,b,atol=1e-4)
