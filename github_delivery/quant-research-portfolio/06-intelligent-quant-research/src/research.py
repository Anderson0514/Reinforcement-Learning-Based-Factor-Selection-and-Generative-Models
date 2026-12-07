"""Independent baselines: policy gradient bandit, Markov transition, CVaR LP.
Not the private multi-stage research implementation. No learned alpha disclosed.
"""
import numpy as np
from scipy.optimize import linprog


def reinforce_bandit(reward, steps=300,lr=.1,seed=42):
    """One-step categorical REINFORCE with moving baseline; pedagogical only."""
    reward=np.asarray(reward,float)
    if reward.ndim!=1 or len(reward)<2 or steps<1 or lr<=0 or not np.isfinite(reward).all():raise ValueError('Invalid reward')
    rng=np.random.default_rng(seed);theta=np.zeros(len(reward));baseline=0.;history=[]
    for _ in range(steps):
        p=np.exp(theta-theta.max());p/=p.sum();a=rng.choice(len(p),p=p);r=reward[a]+rng.normal(0,.1);g=-p.copy();g[a]+=1
        theta+=lr*(r-baseline)*g;baseline=.95*baseline+.05*r;history.append(p.copy())
    return np.array(history)


def markov_transition(states,n_states,alpha=1.):
    s=np.asarray(states)
    if s.ndim!=1 or len(s)<2 or not np.issubdtype(s.dtype,np.integer) or n_states<2 or alpha<=0 or (s<0).any() or (s>=n_states).any():raise ValueError('Invalid states')
    count=np.full((n_states,n_states),float(alpha));np.add.at(count,(s[:-1],s[1:]),1)
    return count/count.sum(axis=1,keepdims=True)


def cvar_portfolio(scenarios,confidence=.9,minimum_mean=None):
    """Long-only full investment, empirical CVaR loss, solved as linear program.
    Decision variables: weights w, threshold eta (free), scenario slacks u>=0.
    """
    r=np.asarray(scenarios,float)
    if r.ndim!=2 or not r.size or not np.isfinite(r).all() or not 0<confidence<1:raise ValueError('Invalid scenarios')
    m,n=r.shape;c=np.r_[np.zeros(n),1.,np.full(m,1/(m*(1-confidence)))];A=np.c_[-r,-np.ones(m),-np.eye(m)];b=np.zeros(m)
    if minimum_mean is not None:A=np.vstack([A,np.r_[-r.mean(axis=0),0.,np.zeros(m)]]);b=np.r_[b,-minimum_mean]
    eq=np.r_[np.ones(n),0.,np.zeros(m)][None,:]
    sol=linprog(c,A_ub=A,b_ub=b,A_eq=eq,b_eq=[1.],bounds=[(0,1)]*n+[(None,None)]+[(0,None)]*m,method='highs')
    if not sol.success:raise RuntimeError(sol.message)
    return sol.x[:n],float(sol.fun)


def cvar_cvxpy(scenarios, confidence=.9):
    """Optional equivalent standard CVXPY formulation; not private optimizer."""
    import cvxpy as cp
    r=np.asarray(scenarios,float)
    if r.ndim!=2 or not r.size or not np.isfinite(r).all() or not 0<confidence<1:raise ValueError('Invalid scenarios')
    m,n=r.shape;w=cp.Variable(n,nonneg=True);eta=cp.Variable();u=cp.Variable(m,nonneg=True)
    p=cp.Problem(cp.Minimize(eta+cp.sum(u)/(m*(1-confidence))),[cp.sum(w)==1,u>=-r@w-eta]);p.solve()
    if p.status not in ('optimal','optimal_inaccurate'):raise RuntimeError(p.status)
    return np.asarray(w.value),float(p.value)
