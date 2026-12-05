"""Raw training-weight intervention and smooth support cohorts.

Intervention is phi=1-w using raw training weights. Smooth memberships use the
full clean rare and corrupted dense pools; sampled REC metrics are also reported.
"""
from pathlib import Path
import json
import sys
import numpy as np
from run_soft_cohorts import atomic,rank,audit,hard_weights,stamp
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'support_sensitivity'))
from score_cache import load_score_cache, TASKS, ARMS, CALIBRATIONS

BANDWIDTHS=(.025,.05,.10)
JITTER_SEEDS=tuple(range(29001,29011))

def sigmoid(x):
    x=np.clip(x,-50,50)
    return 1/(1+np.exp(-x))

def weighted_mean(value,membership):
    denominator=float(np.sum(membership))
    return float(np.dot(value,membership)/denominator) if denominator else None

def smooth_metrics(phi,u,corrupt,bandwidth):
    rare=sigmoid((u-.55)/bandwidth)*(~corrupt)
    dense=sigmoid((.75-u)/bandwidth)*corrupt
    return {'rec_fir':weighted_mean(phi,rare),'dec_recall':weighted_mean(phi,dense),
            'clean_rare_membership_mass':float(rare.sum()),'corrupt_dense_membership_mass':float(dense.sum())}

def pool_metrics(phi,u,corrupt):
    return {'rec_fir':weighted_mean(phi,(u>=.55)&~corrupt),'dec_recall':weighted_mean(phi,(u<=.75)&corrupt)}

def main_continuous(args):
    # Validate every requested task before producing any new result files.
    sources = {task: load_score_cache(args.cache_dir, task, smoke=args.smoke) for task in TASKS}
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    protocol={'created_at_utc':stamp(),'weight_intervention':'phi=1-RAW_weight, weights must lie in [0,1]',
        'smooth_membership':'sigmoid((u-.55)/h) for clean rarity; sigmoid((.75-u)/h) for corrupted density',
        'bandwidths':BANDWIDTHS,'rank_jitter_sd':.01,'jitter_seeds':JITTER_SEEDS,
        'comparison':'smooth vs full hard support pools; sampled benchmark REC also reported separately',
        'scope':'fixed score-cache reanalysis', 'smoke':args.smoke}
    atomic(out/'protocol.json',protocol);cache=[];missing=[]
    if args.cache_dir:
        for task, arrays in sources.items():
            u=rank(arrays['support']);jitters=[np.clip(u+np.random.default_rng(s).normal(0,.01,len(u)),0,1) for s in JITTER_SEEDS]
            for arm in ARMS:
                labels={k:arrays[arm+'_'+k] for k in ('is_rare','is_dense','is_corrupt')};bad=labels['is_corrupt'].astype(bool)
                for score_name in CALIBRATIONS:
                    key=arm+'_score_'+score_name
                    score=arrays[key]
                    for intervention,w in [('hard12',hard_weights(score)),('soft_exp2p8',np.exp(-2.8*score).astype(np.float32))]:
                        phi=1-w;baseline=pool_metrics(phi,u,bad)
                        smooth={str(h):smooth_metrics(phi,u,bad,h) for h in BANDWIDTHS}
                        hard_jitter=[pool_metrics(phi,v,bad) for v in jitters]
                        sens={'hard_pool':{metric:float(np.mean([abs(v[metric]-baseline[metric]) for v in hard_jitter])) for metric in ('rec_fir','dec_recall')}}
                        for h in BANDWIDTHS:
                            values=[smooth_metrics(phi,v,bad,h) for v in jitters]
                            sens[str(h)]={metric:float(np.mean([abs(v[metric]-smooth[str(h)][metric]) for v in values])) for metric in ('rec_fir','dec_recall')}
                        cache.append({'task':task,'placement_seed':2026,'arm':arm,'score':score_name,'intervention':intervention,
                                      'sampled_cohort_audit':audit(w,labels,score),'full_hard_support_pools':baseline,'smooth':smooth,
                                      'boundary_jitter_mean_absolute_error':sens})
        if not cache: missing.append('Three-task score caches not found')
    summary={'created_at_utc':stamp(),'complete_requested_sources':not missing,'missing':missing,
             'smoke':args.smoke, 'reportable':not args.smoke,
             'cache_per_cell':cache,
             'cohort_definition':'Smooth support memberships', 'sensitivity':'Ten rank perturbations per fixed score array'}
    atomic(out/'continuous_audit.json',summary)
    lines=['# Continuous intervention and soft cohorts', '',
           'Intervention = 1 - w, using raw weights.', '',
           f'Cache records: {len(cache)}. Missing requested sources: {missing}.', '',
           'Smooth cohort memberships and boundary jitter results are stored in continuous_audit.json.']
    (out/'continuous_audit.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'event':'soft_cohorts_complete','cache_records':len(cache),'missing':missing}),flush=True)
