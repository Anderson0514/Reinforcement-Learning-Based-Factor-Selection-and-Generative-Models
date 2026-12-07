import numpy as np
import pandas as pd
from src.backtest import evaluate
from src.statistics import fdr_adjust,drawdown


def test_execution_and_frozen_direction():
    rng=np.random.default_rng(7);s=pd.DataFrame(rng.normal(size=(50,4)));p=pd.DataFrame(100*np.exp(np.cumsum(rng.normal(0,.01,(50,4)),axis=0)))
    a=evaluate({'open':p},s,train=20,validation=10,test=10)
    q=p.copy();q.iloc[32:]*=1.1
    b=evaluate({'open':q},s,train=20,validation=10,test=10)
    assert a.direction.iloc[0]==b.direction.iloc[0]
    assert (a.entry_time==a.decision_time+1).all() and (a.exit_time==a.entry_time+1).all()
    assert np.allclose(a.gross-a.cost,a.net)
    assert a.liquidation_turnover.iloc[-1]>0


def test_statistics():
    assert np.allclose(fdr_adjust(np.array([.01,.04,.03]),'BH'),[.03,.04,.04])
    assert abs(drawdown(np.array([.1,-.2]))[1]-.2)<1e-10
