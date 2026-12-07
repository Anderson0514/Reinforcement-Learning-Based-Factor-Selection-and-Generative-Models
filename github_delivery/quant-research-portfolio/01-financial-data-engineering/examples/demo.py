from pathlib import Path
import pandas as pd
from src.pipeline import point_in_time, normalize_news, normalize_positions, aggregate_daily_returns

if __name__=='__main__':
    out=Path('results');out.mkdir(exist_ok=True)
    data=pd.DataFrame({'entity_id':['A','A','A','B'], 'observation_time':['2024-01-31','2024-01-31','2024-02-29','2024-01-31'], 'available_at':['2024-02-05','2024-03-05','2024-03-10','2024-02-08'],'value':[10,11,12,20]})
    data.to_csv('examples/synthetic_releases.csv',index=False)
    point_in_time(data,['2024-02-06','2024-03-06','2024-03-11']).to_csv(out/'pit_snapshot.csv',index=False)
    normalize_news(pd.DataFrame({'published_at':['2024-01-01T08:00:00Z']*2,'headline':['Synthetic revenue rises']*2,'source':['fictional']*2})).to_csv(out/'news_metadata.csv',index=False)
    normalize_positions(pd.DataFrame({'date':['2024-01-02'],'category':['fictional group'],'long_contracts':[100],'short_contracts':[80]})).to_csv(out/'position_features.csv',index=False)
    aggregate_daily_returns(pd.DataFrame({'date':['2024-01-02','2024-01-03'],'entity_id':['A','A'],'return':[.01,-.02]})).to_csv(out/'monthly_returns.csv',index=False)
