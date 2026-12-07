import numpy as np
from src.baseline import walk_forward

def test_test_values_do_not_change_first_forecast_or_selection():
    y=np.random.default_rng(1).normal(size=45)
    a,s=walk_forward(y,train=30,validation=5,test=10,orders=((0,0,0),(1,0,0)))
    z=y.copy();z[35:]+=100
    b,t=walk_forward(z,train=30,validation=5,test=10,orders=((0,0,0),(1,0,0)))
    assert a.time.iloc[0]==35
    assert a.prediction.iloc[0]==b.prediction.iloc[0]
    assert s.order.iloc[0]==t.order.iloc[0]
