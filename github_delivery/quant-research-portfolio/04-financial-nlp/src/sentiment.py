"""Offline supervised baseline and optional caller-supplied transformer inference."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report


def chronological_baseline(frame, cutoff):
    f=frame.copy();f['published_at']=pd.to_datetime(f.published_at,utc=True);f=f.sort_values('published_at')
    c=pd.Timestamp(cutoff);c=c.tz_localize('UTC') if c.tzinfo is None else c.tz_convert('UTC')
    available=pd.to_datetime(f.available_at,utc=True) if 'available_at' in f else f.published_at
    if available.isna().any() or (available<f.published_at).any():raise ValueError('Invalid publication availability')
    train=f[(f.published_at<c)&(available<c)];test=f[f.published_at>=c]
    if set(train.label)!=set(['negative','neutral','positive']) or test.empty:raise ValueError('Need three training classes and a nonempty test set')
    model=make_pipeline(TfidfVectorizer(ngram_range=(1,2)),LogisticRegression(max_iter=1000,random_state=42))
    model.fit(train.text,train.label);p=model.predict_proba(test.text);classes=list(model.classes_)
    result=test.copy();result['prediction']=model.predict(test.text);result['sentiment']=p[:,classes.index('positive')]-p[:,classes.index('negative')]
    return result,classification_report(test.label,result.prediction,labels=['negative','neutral','positive'],output_dict=True,zero_division=0)


def transformer_sentiment(texts, model_path, label_map, batch_size=8):
    """Optional BERT-family classification; only local, pre-obtained model weights.
    label_map maps integer model label IDs to negative/neutral/positive. Verify it
    against the model card and evaluation data before use. No network requests.
    """
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(model_path,local_files_only=True).eval()
    if set(label_map)!=set(range(model.config.num_labels)) or set(label_map.values())!={'negative','neutral','positive'} or len(label_map)!=3 or batch_size<1:
        raise ValueError('Explicit three-class label mapping required')
    out=[];texts=list(texts)
    with torch.no_grad():
        for i in range(0,len(texts),batch_size):
            inp=tok(texts[i:i+batch_size],padding=True,truncation=True,max_length=256,return_tensors='pt')
            p=model(**inp).logits.softmax(-1).cpu().numpy()
            inv={v:k for k,v in label_map.items()};out.extend(p[:,inv['positive']]-p[:,inv['negative']])
    return np.asarray(out)


def aggregate_known_sentiment(frame, decisions):
    """Average sentiment released in (previous decision, current decision]."""
    f=frame.copy();f['available_at']=pd.to_datetime(f.available_at,utc=True);f['published_at']=pd.to_datetime(f.published_at,utc=True)
    if f[['available_at','published_at','sentiment']].isna().any().any() or (f.available_at<f.published_at).any() or not np.isfinite(f.sentiment).all():raise ValueError('Invalid availability')
    d=pd.DatetimeIndex(pd.to_datetime(decisions,utc=True))
    if not d.is_monotonic_increasing or not d.is_unique:raise ValueError('Decisions must be strictly ordered')
    out=[]
    for prev,cur in zip(d[:-1],d[1:]):
        v=f.loc[(f.available_at>prev)&(f.available_at<=cur),'sentiment'];out.append({'decision_time':cur,'news_count':len(v),'sentiment':v.mean() if len(v) else np.nan})
    return pd.DataFrame(out)
