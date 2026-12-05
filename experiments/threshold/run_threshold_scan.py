"""Frozen-score REC/DEC quantile scan; no refitting or placement changes."""
import argparse
import importlib.util
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import platform
import time
import numpy as np

RQ = [.45, .50, .55, .60, .65]
DQ = [.65, .70, .75, .80, .85]
CALS = ['raw_residual', 'armwise_conditional', 'shared_conditional', 'clean_frozen_conditional']
TASKS = ['hopper', 'halfcheetah', 'walker2d']
DESIGNS = ['fixed_8000', 'all_eligible']
ARMS = ['dense_support', 'random_global']
BUDGETS = [.01, .03, .05, .08, .10, .12, .15, .20, .25, .30]
FUNCTIONS = ['_binary_auc', '_caliper_matched_pairs', '_paired_concordance',
             'randomized_top_budget', 'randomized_fixed_fir', 'randomized_fixed_recall', 'operating_audit']

def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')

def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)

def load_metrics(path):
    # Load the shared NumPy implementation, including any helper dependencies.
    spec = importlib.util.spec_from_file_location('supplement_metrics', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    missing = set(FUNCTIONS) - set(vars(module))
    if missing:
        raise ValueError(f'{path}: missing metric definitions {sorted(missing)}; use score_iql_bench/_metrics.py')
    return {name: getattr(module, name) for name in FUNCTIONS}

def check_metrics(api):
    np.testing.assert_array_equal(api['randomized_top_budget'](np.array([0.,1.,1.,2.]), .5), [0,.5,.5,1])
    scores = np.array([.9,.8,.8,.1])
    rec = np.array([False,True,False,True])
    dec = ~rec
    np.testing.assert_allclose(api['randomized_fixed_fir'](scores, dec, rec, .25), [.25,.75], atol=1e-14)
    np.testing.assert_allclose(api['randomized_fixed_fir'](np.ones(4), dec, rec, .1), [.1,.1], atol=1e-14)
    assert api['_binary_auc'](np.ones(4), dec) == .5
    return {'tie_budget_hand_example': True, 'fixed_fir_hand_example': True,
            'all_tied_fixed_fir': True, 'all_tied_auc': True}

def measure(api, scores, rec, dec, support, corrupt, context):
    assert rec.any() and dec.any() and not np.any(rec & corrupt)
    operating = api['operating_audit'](scores, rec, dec, budgets=BUDGETS)
    ri, di = api['_caliper_matched_pairs'](support, rec, dec, .0025)
    row = dict(context, rec_n=int(rec.sum()), dec_n=int(dec.sum()), corrupt_n=int(corrupt.sum()),
               pooled_auc=float(api['_binary_auc'](scores, corrupt)), matched_pairs=len(ri),
               mcc_auc=None, pair_concordance=None)
    if len(ri):
        row['mcc_auc'] = api['_binary_auc'](scores[np.r_[ri,di]], np.r_[np.zeros(len(ri),bool),np.ones(len(di),bool)])
        row['pair_concordance'] = api['_paired_concordance'](scores, ri, di)
    for name, value in operating['budget_frontier'].items():
        row['fir_b'+name] = value['rare_clean_fir']
        row['recall_b'+name] = value['dense_corrupt_recall']
    for name, value in operating['fixed_rare_clean_fir'].items():
        assert abs(value['rare_clean_fir']-float(name)) < 1e-12
        row['recall_fir'+name] = value['dense_corrupt_recall']
    return row

def main():
    global measure
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', type=Path, default=Path(__file__).resolve().parents[2], help='Package root')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--support-cache', type=Path, required=True, help='Completed support sweep directory, including all three placement seeds')
    p.add_argument('--metric-source', type=Path, help='Default: package score_iql_bench/_metrics.py')
    p.add_argument('--fast', action='store_true')
    args = p.parse_args()
    root, out = args.workspace, args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out/'protocol.json').exists():
        raise RuntimeError('Output already initialized; use a fresh directory')
    metric_source = args.metric_source or root/'score_iql_bench/_metrics.py'
    api = load_metrics(metric_source)
    check_metrics(api)
    inputs = []
    for task in TASKS:
        for seed in [2026,2027,2028]:
            inputs.append(dict(task=task, seed=seed, path=str(args.support_cache/task/f'baseline_c{seed}.npz'),
                               coordinates=str(args.support_cache/task/'coordinates.npz')))
    for inp in inputs:
        for field in ('path', 'coordinates'):
            if not Path(inp[field]).is_file():
                raise FileNotFoundError(f"Missing support-sweep input: {inp[field]}")
    protocol = dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
        design='Fixed support, corruption placement, labels, residuals and calibrated scores; vary evaluation cohorts.',
        rare_quantiles=RQ, dense_quantiles=DQ, calibrations=CALS, cohort_designs=DESIGNS,
        fixed_rec_size=8000, primary_fixed_fir=.10, secondary_global_budget=.12, budgets=BUDGETS,
        cohort_rule='REC candidates: clean and U>=quantile(U,qR); DEC: corrupt and U<=quantile(U,qD). Fixed-size REC uses the same index permutation default_rng(500000+placement_seed) across all thresholds and both arms. Secondary uses all eligible clean candidates.',
        anchor_note='At .55/.75 the fixed-size REC uses common-index resampling from the fixed_score_regrouping baseline. Original-cohort metrics are reported separately.',
        scope='Three fixed 100k tasks, three placement seeds, detector seed 0 and perturbation seed 9001.',
        inputs=inputs, metric_source=str(metric_source),
        metric_engine='cached_exact' if args.fast else 'original_uncached',
        summary='First average paired dense-minus-random differences over seeds within each task, then average the three tasks equally; report all grid cells and their mean range.')
    write_json(out/'protocol.json', protocol)
    if args.fast:
        from threshold_fast import make_measure
        measure = make_measure(api, BUDGETS)
    write_json(out/'environment.json', dict(python=platform.python_version(), numpy=np.__version__, platform=platform.platform()))
    rows, anchors, started = [], [], time.monotonic()
    for inp in inputs:
        task, seed = inp['task'], inp['seed']
        with np.load(inp['path']) as z:
            with np.load(inp['coordinates']) as coordinates:
                u = coordinates['baseline'].copy()
            assert u.shape == (100000,) and np.isfinite(u).all()
            priority = np.random.default_rng(500000+seed).permutation(len(u))
            rcut = {q:np.quantile(u,q) for q in RQ}
            dcut = {q:np.quantile(u,q) for q in DQ}
            for arm in ARMS:
                corrupt, original_rec = z[arm+'_is_corrupt'], z[arm+'_is_rare']
                assert corrupt.dtype==bool and corrupt.sum()==12000 and original_rec.sum()==8000
                assert np.array_equal(z[arm+'_is_dense'], u<=dcut[.75])
                cohorts = {}
                for rq in RQ:
                    eligible = (u >= rcut[rq]) & ~corrupt
                    ix = priority[eligible[priority]][:8000]
                    assert len(ix)==8000
                    selected = np.zeros(len(u),bool); selected[ix] = True
                    cohorts['fixed_8000',rq] = selected
                    cohorts['all_eligible',rq] = eligible
                for a,b in zip(RQ[:-1],RQ[1:]):
                    assert not np.any(cohorts['all_eligible',b] & ~cohorts['all_eligible',a])
                for cal in CALS:
                    key = arm+'_'+cal
                    scores = z[key]
                    assert scores.shape==u.shape and np.isfinite(scores).all()
                    anchor = measure(api,scores,original_rec,corrupt&(u<=dcut[.75]),u,corrupt,
                                     dict(task=task,seed=seed,arm=arm,calibration=cal,design='original_cohort',rq=.55,dq=.75))
                    anchors.append(anchor)
                    for design in DESIGNS:
                        for rq in RQ:
                            rec = cohorts[design,rq]
                            for dq in DQ:
                                dec = corrupt & (u<=dcut[dq])
                                row = measure(api,scores,rec,dec,u,corrupt,
                                    dict(task=task,seed=seed,arm=arm,calibration=cal,design=design,rq=rq,dq=dq,
                                         rec_cutoff=float(rcut[rq]),dec_cutoff=float(dcut[dq]),
                                         eligible_rec_n=int(cohorts['all_eligible',rq].sum()),
                                         rec_jaccard_original=float((rec&original_rec).sum()/(rec|original_rec).sum())))
                                assert abs(row['pooled_auc']-anchor['pooled_auc'])<1e-14
                                rows.append(row)
        write_csv(out/'metrics.csv', rows)
        write_json(out/'PROGRESS.json', dict(task=task,seed=seed,rows=len(rows),elapsed_seconds=time.monotonic()-started))
        print('COMPLETE_INPUT',task,seed,'rows',len(rows),flush=True)
    metrics = ['pooled_auc','fir_b0.12','recall_b0.12','recall_fir0.05','recall_fir0.10','recall_fir0.20','recall_fir0.25','matched_pairs']
    keycols = ['task','seed','calibration','design','rq','dq']
    lookup = {tuple(r[k] for k in keycols)+(r['arm'],):r for r in rows}
    differences=[]
    for r in rows:
        if r['arm']!='dense_support': continue
        other=lookup[tuple(r[k] for k in keycols)+('random_global',)]
        differences.append(dict({k:r[k] for k in keycols},**{k:r[k]-other[k] for k in metrics}))
    summaries=[]
    for design in DESIGNS:
        for cal in CALS:
            for rq in RQ:
                for dq in DQ:
                    selected=[r for r in differences if (r['design'],r['calibration'],r['rq'],r['dq'])==(design,cal,rq,dq)]
                    for metric in metrics:
                        taskmeans=[np.mean([r[metric] for r in selected if r['task']==t]) for t in TASKS]
                        summaries.append(dict(design=design,calibration=cal,rq=rq,dq=dq,metric=metric,
                            mean=float(np.mean(taskmeans)),min_task_mean=float(min(taskmeans)),max_task_mean=float(max(taskmeans)),
                            negative_units=sum(r[metric]<-1e-12 for r in selected),positive_units=sum(r[metric]>1e-12 for r in selected),n_units=len(selected),n_tasks=3))
    ranges=[]
    for design in DESIGNS:
        for cal in CALS:
            for metric in metrics:
                cells=[r for r in summaries if (r['design'],r['calibration'],r['metric'])==(design,cal,metric)]
                vals=np.array([r['mean'] for r in cells])
                ranges.append(dict(design=design,calibration=cal,metric=metric,minimum=float(vals.min()),maximum=float(vals.max()),
                    negative_grid_means=int((vals < -1e-12).sum()),positive_grid_means=int((vals > 1e-12).sum()),n_grid=25))
    assert len(rows)==len(inputs)*2*4*2*25
    write_csv(out/'original_cohort_anchors.csv',anchors)
    write_csv(out/'paired_differences.csv',differences)
    write_csv(out/'summary.csv',summaries)
    write_json(out/'summary.json',dict(ranges=ranges,inputs=len(inputs),grid_cells=25,rows=len(rows)))
    write_json(out/'COMPLETE.json',dict(completed_at_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started,
                                       rows=len(rows)))
    print('SCAN_COMPLETE',json.dumps(ranges),flush=True)

if __name__=='__main__':
    main()
