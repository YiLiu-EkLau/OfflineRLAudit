"""Shared score/selection helpers and the soft-cohort experiment entry point."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import numpy as np

LAMBDAS = (0., .125, .25, .5, 1., 2., 4.)
BASES = ('conditional', 'raw', 'mix_half')


def stamp(): return datetime.now(timezone.utc).isoformat()


def atomic(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temp,path)


def save_arrays(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    with temp.open('wb') as f: np.savez_compressed(f,**arrays)
    os.replace(temp,path)


def rank(x):
    order=np.argsort(x,kind='stable');out=np.empty(len(x),np.float32)
    out[order]=np.arange(len(x),dtype=np.float32)/len(x)
    return out


def candidates(raw,cond,support):
    bases={'conditional':cond,'raw':raw,'mix_half':.5*raw+.5*cond};u=rank(support)
    return {f'{base}_g{str(g).replace(".","p")}':np.asarray(bases[base]-g*u,np.float32)
            for base in BASES for g in LAMBDAS}


def hard_weights(score,budget=.12):
    if score.ndim!=1 or not np.isfinite(score).all(): raise ValueError('Invalid score')
    w=np.ones(len(score),np.float32)
    w[np.argsort(-score,kind='stable')[:int(budget*len(score))]]=0
    return w


def auc(score,positive):
    from scipy.stats import rankdata
    y=np.asarray(positive,bool);n=int(y.sum())
    if n==0 or n==len(y): return None
    return float((rankdata(score)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))


def audit(weights,labels,score=None):
    w=np.asarray(weights,np.float64)
    if not np.isfinite(w).all() or (w<0).any() or (w>1).any(): raise ValueError('Audit requires RAW weights in [0,1]')
    bad=labels['is_corrupt'].astype(bool);rec=labels['is_rare'].astype(bool)&~bad;dec=labels['is_dense'].astype(bool)&bad
    phi=1-w
    out={'n':len(w),'budget':float(phi.mean()),'rec_n':int(rec.sum()),'dec_n':int(dec.sum()),
         'rec_fir':float(phi[rec].mean()) if rec.any() else None,
         'dec_recall':float(phi[dec].mean()) if dec.any() else None,
         'all_corrupt_recall':float(phi[bad].mean()) if bad.any() else None,
         'retained_rec_mass':float(w[rec].sum()),'retained_clean_mass':float(w[~bad].sum()),
         'effective_sample_size':float(w.sum()**2/(w@w)) if w@w else 0.,
         'pooled_auc':auc(score,bad) if score is not None else None}
    return out


def choose(records):
    names=list(records[0]['metrics']);means={name:{k:float(np.mean([r['metrics'][name][k] for r in records]))
        for k in ('pooled_auc','rec_fir','dec_recall')} for name in names}
    feasible=[n for n in names if means[n]['rec_fir']<=.10]
    selected_auc=max(names,key=lambda n:means[n]['pooled_auc'])
    selected_audit=max(feasible,key=lambda n:means[n]['dec_recall']) if feasible else min(names,key=lambda n:(means[n]['rec_fir'],-means[n]['dec_recall']))
    return {'auc_choice':selected_auc,'audit_choice':selected_audit,'feasible':feasible,'fallback':not bool(feasible),
            'metrics':means,'roles':{'conditional':'conditional_g0p0','auc_selected':selected_auc,'audit_selected':selected_audit}}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    continuous = commands.add_parser('continuous', help='Evaluate fixed interventions with hard and soft cohorts')
    continuous.add_argument('--cache-dir', type=Path, required=True)
    continuous.add_argument('--out', type=Path, required=True)
    continuous.add_argument('--smoke', action='store_true', help='Accept reduced score caches for execution checks; results are not formal')
    args = parser.parse_args()
    from soft_cohorts import main_continuous
    main_continuous(args)


if __name__ == '__main__':
    main()
