from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.research import reinforce_bandit,markov_transition,cvar_portfolio

if __name__=='__main__':
    rng=np.random.default_rng(42);hist=reinforce_bandit([-.1,.2,.05],steps=500);s=np.zeros(100,dtype=int)
    true=np.array([[.85,.15],[.25,.75]])
    for i in range(1,len(s)):s[i]=rng.choice(2,p=true[s[i-1]])
    P=markov_transition(s[:70],2);test=s[70:];ll=-np.log(P[s[69:-1],test]).mean()
    returns=rng.normal([.001,.0007,.0003],[.025,.015,.008],size=(180,3));w,v=cvar_portfolio(returns[:120]);loss=-returns[120:]@w
    out=Path('results');out.mkdir(exist_ok=True);pd.DataFrame(hist,columns=['action0','action1','action2']).to_csv(out/'policy_probabilities.csv',index=False);pd.DataFrame(P).to_csv(out/'markov_transition.csv',index=False);pd.DataFrame({'asset':['SYN0','SYN1','SYN2'],'weight':w}).to_csv(out/'cvar_weights.csv',index=False)
    pd.DataFrame([{'markov_test_log_loss':ll,'train_cvar_objective':v,'test_mean_loss':loss.mean(),'test_worst_loss':loss.max()}]).to_csv(out/'metrics.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,3));ax.plot(hist);ax.set(title='Toy REINFORCE: action probabilities',xlabel='Training step',ylabel='Probability');ax.legend(['Action 0','Action 1','Action 2']);fig.tight_layout();fig.savefig(out/'policy.png',dpi=150);plt.close(fig)
