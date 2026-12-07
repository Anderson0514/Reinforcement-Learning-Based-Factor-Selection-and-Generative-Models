from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from src.sentiment import chronological_baseline,aggregate_known_sentiment

if __name__=='__main__':
    train=[('Profit rises and demand improves','positive'),('Revenue growth beats forecasts','positive'),('Strong earnings and profit growth','positive'),('Loss widens as demand falls','negative'),('Revenue declines and costs rise','negative'),('Weak earnings and growing loss','negative'),('Board meeting scheduled for Friday','neutral'),('Company releases quarterly filing','neutral'),('Annual meeting date announced','neutral')]
    test=[('Profit growth improves','positive'),('Demand falls and loss widens','negative'),('Board meeting date announced','neutral'),('Strong profit and revenue growth','positive'),('Weak revenue and earnings decline','negative'),('Quarterly filing scheduled','neutral')]
    f=pd.DataFrame(train+test,columns=['text','label']);f['published_at']=pd.date_range('2024-01-01',periods=len(f),freq='D',tz='UTC');f['available_at']=f.published_at+pd.Timedelta(hours=2)
    f.to_csv('examples/synthetic_headlines.csv',index=False)
    pred,report=chronological_baseline(f,'2024-01-10');out=Path('results');out.mkdir(exist_ok=True)
    pred.to_csv(out/'predictions.csv',index=False);pd.DataFrame(report).T.to_csv(out/'classification_report.csv')
    agg=aggregate_known_sentiment(pred,pd.date_range('2024-01-10',periods=7,freq='D',tz='UTC'));agg.to_csv(out/'daily_sentiment.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,3));ax.bar(agg.decision_time,agg.sentiment);ax.axhline(0,color='grey',lw=.8);ax.set(title='Synthetic headlines: TF-IDF baseline scores',ylabel='P(positive) - P(negative)');fig.autofmt_xdate();fig.tight_layout();fig.savefig(out/'sentiment.png',dpi=150);plt.close(fig)
