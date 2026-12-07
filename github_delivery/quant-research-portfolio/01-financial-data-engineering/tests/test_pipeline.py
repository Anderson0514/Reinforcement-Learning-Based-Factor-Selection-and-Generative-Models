import pandas as pd
import pytest
from src.pipeline import point_in_time,validate_events,aggregate_daily_returns

def test_revision_and_new_release():
    f=pd.DataFrame({'entity_id':['A']*3,'observation_time':['2024-01-31','2024-02-29','2024-01-31'],'available_at':['2024-02-05','2024-03-05','2024-03-10'],'value':[1,2,9]})
    assert point_in_time(f,['2024-02-01']).empty
    assert point_in_time(f,['2024-02-06','2024-03-11']).value.tolist()==[1,2]
    with pytest.raises(ValueError): validate_events(pd.concat([f,f]))

def test_compounding():
    f=pd.DataFrame({'date':['2024-01-02','2024-01-03'],'entity_id':['A','A'],'return':[.1,-.1]})
    assert aggregate_daily_returns(f)['return'].iloc[0]==pytest.approx(-.01)
