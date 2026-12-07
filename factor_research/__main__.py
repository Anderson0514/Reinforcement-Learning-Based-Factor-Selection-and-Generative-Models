"""Command-line entry point; every run has an isolated output directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pandas as pd
from . import generation, screening


def screen(data, out, episodes, seeds, alpha_max=292):
    data, out = Path(data).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    old = Path.cwd()
    try:
        os.chdir(out)
        logs, dyn, coq = [], [], []
        for i, seed in enumerate(seeds):
            log, d, c = screening.run_training_pacppo(str(data), episodes=episodes, seed=seed,
                alpha_max=alpha_max, force_rebuild_features=i==0)
            logs.append(log.assign(seed=seed))
            if d is None or c is None:
                raise RuntimeError('Factor importance was not produced')
            dyn.append(screening.rank_to_points(d).rename(f'seed_{seed}'))
            coq.append(screening.rank_to_points(c).rename(f'seed_{seed}'))
        for label, pts in [('dynamicPAC',dyn),('coqueret',coq)]:
            rank, mat = screening.aggregate_points(pts)
            rank.to_csv(f'final_rank_{label}.csv')
            mat.to_csv(f'points_matrix_{label}.csv')
        pd.concat(logs,ignore_index=True).to_csv('training_logs_all_seeds.csv',index=False)
    finally:
        os.chdir(old)


def backtest(screen_dir, out, top_k=10, lookback=60, rank_mode='coqueret', frequency='W'):
    from . import portfolio as p
    screen_dir, out = Path(screen_dir).resolve(), Path(out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    r = p.load_test_returns_from_npz(str(screen_dir/'heldout_test_data_pacppo.npz'))
    if len(r) <= lookback+1 or lookback<20:
        raise ValueError('Holdout must have more than lookback+1 dates; lookback >= 20')
    w = p.run_rebalance_weights(r,str(screen_dir/f'final_rank_{rank_mode}.csv'),
        str(screen_dir/'alpha_001_292_features_cache.npz'),top_k,lookback,frequency)
    if w.empty:
        raise RuntimeError('No rebalance weights produced')
    w.to_csv(out/'weights.csv')
    daily = w.reindex(r.index,method='ffill').fillna(0)
    net = p.compute_strategy_returns_tw_cost(r,daily,p.BROKERAGE_BPS,p.SELL_TAX_BPS,p.SLIPPAGE_BPS)
    gross = p.compute_strategy_returns_tw_cost(r,daily,0,0,0)
    benchmark=p.build_market_return(r)
    pd.DataFrame(dict(net_return=net,gross_return=gross,benchmark_return=benchmark,
                      simple_nav=1+net.cumsum(),compound_nav=(1+net).cumprod())).to_csv(out/'returns.csv')
    stats=p.performance_metrics(net,benchmark)
    pd.Series(stats,name='value').to_csv(out/'metrics.csv')
    fig=p.plot_equity(net,benchmark,'Holdout cumulative arithmetic return')
    fig.savefig(out/'equity.png',dpi=150)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='cmd',required=True)
    g=sub.add_parser('generate'); s=sub.add_parser('screen'); b=sub.add_parser('backtest')
    for x in (g,s):
        x.add_argument('--data',required=True,type=Path); x.add_argument('--out',required=True,type=Path)
        x.add_argument('--episodes',type=int,default=300); x.add_argument('--alpha-max',type=int,default=292)
    g.add_argument('--seed',type=int,default=123); g.add_argument('--max-depth',type=int,default=6); g.add_argument('--top-k',type=int,default=25)
    s.add_argument('--seeds',type=int,nargs='+',default=list(range(21)))
    b.add_argument('--screen-dir',required=True,type=Path); b.add_argument('--out',required=True,type=Path)
    b.add_argument('--top-k',type=int,default=10); b.add_argument('--lookback',type=int,default=60); b.add_argument('--rank-mode',choices=['coqueret','dynamicPAC'],default='coqueret'); b.add_argument('--frequency',choices=['D','W','M','Q'],default='W')
    a=parser.parse_args()
    if a.cmd in ('generate','screen'):
        if not a.data.is_file(): parser.error(f'Data file not found: {a.data}')
        if not 1<=a.alpha_max<=292 or a.episodes<1: parser.error('Invalid alpha-max or episode count')
    if a.out.exists() and any(a.out.iterdir()): parser.error('Output directory must be empty; use a new run directory')
    a.out.mkdir(parents=True,exist_ok=True)
    manifest={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    if a.cmd in ('generate','screen'):
        manifest['input_sha256']=hashlib.sha256(a.data.read_bytes()).hexdigest()
    (a.out/'run_config.json').write_text(json.dumps(manifest,indent=2))
    if a.cmd=='generate': generation.run_generation(str(a.data),str(a.out),episodes=a.episodes,seed=a.seed,max_depth=a.max_depth,min_depth=min(2,a.max_depth),top_k=a.top_k,alpha_max_i=a.alpha_max)
    elif a.cmd=='screen': screen(a.data,a.out,a.episodes,a.seeds,a.alpha_max)
    else: backtest(a.screen_dir,a.out,a.top_k,a.lookback,a.rank_mode,a.frequency)

if __name__=='__main__': main()
