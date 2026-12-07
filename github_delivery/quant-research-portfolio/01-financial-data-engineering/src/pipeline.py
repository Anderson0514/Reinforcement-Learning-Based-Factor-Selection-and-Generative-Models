"""Public point-in-time data contract; no proprietary sources or live scraping."""
import pandas as pd
import numpy as np


def validate_events(frame):
    f = frame.copy()
    required = {'entity_id', 'observation_time', 'available_at', 'value'}
    if not required.issubset(f):
        raise ValueError(f'Missing columns: {required-set(f)}')
    for c in ['observation_time', 'available_at']:
        f[c] = pd.to_datetime(f[c], utc=True, errors='raise')
    f['value'] = pd.to_numeric(f['value'], errors='raise')
    if f[list(required)].isna().any().any() or not np.isfinite(f.value).all():
        raise ValueError('Missing or invalid event field')
    if (f.available_at < f.observation_time).any():
        raise ValueError('Release before observation')
    if f.duplicated(['entity_id','observation_time','available_at']).any():
        raise ValueError('Ambiguous duplicate release')
    return f.sort_values(['entity_id','available_at','observation_time'])


def point_in_time(events, decisions):
    """Select most recent observation known at decision time, then latest revision."""
    e = validate_events(events)
    rows = []
    for d in pd.to_datetime(decisions, utc=True):
        known = e[e.available_at <= d]
        latest = (known.sort_values(['observation_time','available_at'])
                  .groupby('entity_id', sort=False).tail(1))
        for item in latest.itertuples(index=False):
            rows.append({'decision_time':d, 'entity_id':item.entity_id,
                         'observation_time':item.observation_time,
                         'available_at':item.available_at,'value':item.value})
    return pd.DataFrame(rows, columns=['decision_time','entity_id','observation_time','available_at','value'])


def aggregate_daily_returns(frame):
    """Daily -> monthly, using compounded simple returns. No upsampling."""
    f = frame.copy()
    f['date'] = pd.to_datetime(f.date)
    f['return'] = pd.to_numeric(f['return'],errors='raise')
    if f.duplicated(['entity_id','date']).any() or not np.isfinite(f['return']).all() or (f['return']<=-1).any():
        raise ValueError('Invalid daily returns')
    f['month'] = f.date.dt.to_period('M').astype(str)
    return f.groupby(['entity_id','month'])['return'].agg(lambda s: (1+s).prod()-1).reset_index()


def normalize_news(frame):
    """Normalize caller-supplied, authorized metadata, not article body content."""
    f = frame[['published_at','headline','source']].copy()
    f['published_at'] = pd.to_datetime(f.published_at,utc=True,errors='raise')
    f['headline'] = f.headline.astype('string').str.strip()
    if f.isna().any().any() or f.headline.eq('').any():
        raise ValueError('Empty news record')
    return f.drop_duplicates().sort_values('published_at').reset_index(drop=True)


def normalize_positions(frame):
    f = frame[['date','category','long_contracts','short_contracts']].copy()
    f['date'] = pd.to_datetime(f.date)
    for c in ['long_contracts','short_contracts']:
        f[c] = pd.to_numeric(f[c],errors='raise')
    v=f[['long_contracts','short_contracts']].to_numpy()
    if f.isna().any().any() or not np.isfinite(v).all() or (v<0).any() or (v%1!=0).any() or f.duplicated(['date','category']).any():
        raise ValueError('Invalid position records')
    f['net_contracts']=f.long_contracts-f.short_contracts
    return f.sort_values(['date','category'])
