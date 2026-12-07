import pandas as pd
from src.sentiment import aggregate_known_sentiment

def test_future_news_not_visible():
    f=pd.DataFrame({'published_at':['2024-01-01'],'available_at':['2024-01-03'],'sentiment':[.7]})
    a=aggregate_known_sentiment(f,['2024-01-01','2024-01-02','2024-01-03'])
    assert a.news_count.tolist()==[0,1]
    assert a.sentiment.iloc[1]==.7
