"""Fixed-score regrouping AND rebuilt paired placement, reported separately.

Reuses the reward-corruption generator, detector, calibration maps and
tie-neutral metrics.
"""
import argparse
import itertools
import json
from pathlib import Path
import sys
import time
import numpy as np
from common import now, write_json, save_config, csv_write, describe
from score_cache import load_score_cache

VARIANTS = [('baseline',20,8,0),('k10',10,8,0),('k40',40,8,0),
            ('dim4',20,4,0),('dim12',20,12,0),('projseed1',20,8,1),('projseed2',20,8,2)]
TASKS = ['hopper','halfcheetah','walker2d']
SEEDS = [2026,2027,2028]
CALIBRATIONS = ['raw_residual','armwise_conditional','shared_conditional','clean_frozen_conditional']
BUDGETS = [.01,.03,.05,.08,.10,.12,.15,.20,.25,.30]


def cohort_reselection(u, corrupt, priority):
    """Same index priority across U; no response/outcome-dependent selection."""
    eligible = (u >= np.quantile(u,.55)) & ~corrupt
    selected = priority[eligible[priority]][:int(.08*len(u))]
    if len(selected)!=int(.08*len(u)):
        raise ValueError('Too few rare-clean candidates; no fallback')
    rec = np.zeros(len(u),dtype=bool)
    rec[selected] = True
    dense = u <= np.quantile(u,.75)
    return rec, dense


def metric_rows(score, rec, corrupt, dense, u, context, api):
    dec = corrupt & dense
    assert rec.any() and dec.any() and not (rec & corrupt).any()
    op = api['operating_audit'](score,rec,dec,budgets=BUDGETS)
    r_idx,d_idx = api['_caliper_matched_pairs'](u,rec,dec,caliper=.0025)
    base = dict(context,rec_n=int(rec.sum()),dec_n=int(dec.sum()),
                corrupt_n=int(corrupt.sum()),dec_fraction_of_corrupt=float(dec.sum()/corrupt.sum()),
                pooled_auc=float(api['_binary_auc'](score,corrupt)),matched_pairs=len(r_idx))
    if len(r_idx):
        ix=np.r_[r_idx,d_idx]; y=np.r_[np.zeros(len(r_idx),bool),np.ones(len(d_idx),bool)]
        base.update(mcc_auc=float(api['_binary_auc'](score[ix],y)),
                    pair_concordance=float(api['_paired_concordance'](score,r_idx,d_idx)),
                    max_pair_support_gap=float(np.max(np.abs(u[r_idx]-u[d_idx]))))
    for b, d in op['budget_frontier'].items():
        base['fir_b'+b]=d['rare_clean_fir'];base['recall_b'+b]=d['dense_corrupt_recall']
    for b,d in op['fixed_rare_clean_fir'].items():
        assert abs(d['rare_clean_fir']-float(b))<1e-10
        base['recall_fir'+b]=d['dense_corrupt_recall']
    return base


def summarize(rows):
    keys=['pooled_auc','fir_b0.12','recall_b0.12','recall_fir0.10']
    lookup={(r['design'],r['task'],r['seed'],r['variant'],r['calibration'],r['arm']):r for r in rows}
    expected=set(itertools.product(['fixed_score_regrouping','rebuilt_placement'],TASKS,SEEDS,
                                  [v[0] for v in VARIANTS],CALIBRATIONS,['dense_support','random_global']))
    if len(lookup)!=len(rows) or set(lookup)!=expected:
        raise ValueError(f'Support sweep is incomplete or duplicated: expected {len(expected)} distinct cells, '
                         f'found {len(rows)} rows and {len(lookup)} distinct cells. Finish the sweep before summarizing.')
    diffs=[]
    for key,r in lookup.items():
        design,task,seed,variant,cal,arm=key
        if arm!='dense_support': continue
        other=lookup[(design,task,seed,variant,cal,'random_global')]
        diffs.append(dict(design=design,task=task,seed=seed,variant=variant,calibration=cal,
                          **{k:r[k]-other[k] for k in keys}))
    summary=[]
    for design in ['fixed_score_regrouping','rebuilt_placement']:
        for variant,*_ in VARIANTS:
            for cal in CALIBRATIONS:
                selected=[r for r in diffs if (r['design'],r['variant'],r['calibration'])==(design,variant,cal)]
                if not selected: continue
                for metric in keys:
                    summary.append(dict(design=design,variant=variant,calibration=cal,metric=metric,
                                        **describe([r[metric] for r in selected])))
    return diffs,summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2],help='Package root')
    parser.add_argument('--data-dir',type=Path,help='100k NPZ directory; default ROOT/data')
    parser.add_argument('--cache-dir',type=Path,help='Three-task score cache; default ROOT/results/runtime')
    parser.add_argument('--summarize-only',action='store_true',help='Rebuild summaries from OUT/metrics.csv without fitting')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    root=args.root;out=args.out;out.mkdir(parents=True,exist_ok=True)
    if args.summarize_only:
        import csv
        raw=list(csv.DictReader((out/'metrics.csv').open(encoding='utf-8-sig')))
        text_columns={'design','task','variant','calibration','arm'}
        rows=[{k:(v if k in text_columns else int(v) if k=='seed' else float(v) if v else None) for k,v in row.items()} for row in raw]
        diffs,summary=summarize(rows)
        csv_write(out/'paired_differences.csv',diffs);csv_write(out/'summary.csv',summary)
        protocol=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
        write_json(out/'summary.json',dict(rows=len(rows),summaries=summary,scope=protocol['scope']))
        return
    sys.path.insert(0,str(root))
    import torch
    import score_iql_bench.detectors as det
    from score_iql_bench.npz_corruption import load_npz_dict,make_support_corruption
    from run_support_sensitivity import support_coordinate
    torch.set_num_threads(8)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required, no silent fallback')
    protocol=dict(schema=1,tasks=TASKS,variants=VARIANTS,placement_seeds=SEEDS,detector_seed=0,
        n=100000,folds=3,epochs=10,perturbation_seed=9001,rare_fraction=.08,corrupt_fraction=.12,
        rare_quantile=.55,dense_quantile=.75,reward_shift=.1,reward_noise=.05,
        calibrations=CALIBRATIONS,budgets=BUDGETS,primary_fixed_fir=.10,secondary_budget=.12,
        designs={'fixed_score_regrouping':'Baseline-coordinate corruption, residuals, and calibrated scores are held fixed. All seven coordinates use a common random index priority to resample 8000 clean REC members. DEC is corruption intersected with the new dense pool.',
                 'rebuilt_placement':'Each coordinate independently defines paired dense/random corruption; reuse the same perturbation seed/multiset. Fit both arm residual models, construct all calibration controls using that coordinate. Clean residual model reused within task.'},
        scope='Three fixed 100k task prefixes, three placement seeds and one detector seed; all coordinate variants reported.',
        data_dir=str((args.data_dir or root/'data').resolve()),
        cache_dir=str((args.cache_dir or root/'results/runtime').resolve()))
    save_config(out/'protocol.json',protocol)
    if (out/'COMPLETE.json').exists(): raise RuntimeError('Already completed; refusing new execution')
    write_json(out/'START.json',dict(started_at_utc=now(),
        torch=torch.__version__,numpy=np.__version__,gpu=torch.cuda.get_device_name(0)))
    rows=[];counts=[];started=time.monotonic()
    api={n:getattr(det,n) for n in ['operating_audit','_binary_auc','_caliper_matched_pairs','_paired_concordance']}
    for task in TASKS:
        data_path=(args.data_dir or root/'data')/f'{task}_medium-v2_official_100k.npz'
        clean=load_npz_dict(str(data_path));features=np.c_[clean['observations'],clean['actions']].astype(np.float32)
        assert len(features)==100000
        taskdir=out/task;taskdir.mkdir(exist_ok=True)
        coords={}
        for name,k,dim,seed in VARIANTS:
            coords[name],_,_=support_coordinate(features,det.robust_scale,k,dim,seed,workers=8)
        # Full-input reference equivalence; not merely a 512-row smoke test.
        ref=det.knn_support_score(features,k=20)
        assert np.array_equal(ref,coords['baseline'])
        np.savez_compressed(taskdir/'coordinates.npz',**coords)
        old=load_score_cache(args.cache_dir or root/'results/runtime', task)
        assert np.array_equal(old['support'],coords['baseline'])
        cleanres=old['residual_clean'].copy()
        baseline_bundles={}
        for variant,*_ in VARIANTS:
            u=coords[variant]
            for seed in SEEDS:
                pair={};shifts=[]
                for arm in ['dense_support','random_global']:
                    data,lab=make_support_corruption(clean,rare_frac=.08,dense_corrupt_frac=.12,
                        rare_support_q=.55,dense_support_q=.75,support_k=20,
                        action_corruption='none',reward_corruption='symmetric_shift',
                        reward_boost=.1,reward_noise=.05,corruption_selection=arm,
                        seed=seed,placement_seed=seed,perturbation_seed=9001,precomputed_support=u)
                    shifts.append(np.sort((data['rewards']-clean['rewards'])[lab.is_corrupt]))
                    if variant=='baseline' and seed==2026:
                        for name in ['is_rare','is_dense','is_corrupt']:
                            assert np.array_equal(getattr(lab,name),old[f'{arm}_{name}'])
                        residual=old[f'residual_{arm}'].copy()
                    else:
                        residual=det.crossfit_reward_residual(features,data['rewards'],folds=3,epochs=10,seed=0,device='cuda')
                    assert np.isfinite(residual).all()
                    pair[arm]=dict(lab=lab,residual=residual)
                assert np.allclose(shifts[0],shifts[1],atol=2e-6,rtol=0)
                shared=det.fit_conditional_rank_calibrator(np.r_[pair['dense_support']['residual'],pair['random_global']['residual']],np.r_[u,u],bins=10)
                frozen=det.fit_conditional_rank_calibrator(cleanres,u,bins=10)
                cache={}
                for arm,bundle in pair.items():
                    lab=bundle['lab'];res=bundle['residual']
                    scores={'raw_residual':det.robust_scale(res),
                        'armwise_conditional':det.conditional_z_score(res,u,bins=10),
                        'shared_conditional':det.apply_conditional_rank_calibrator(res,u,shared),
                        'clean_frozen_conditional':det.apply_conditional_rank_calibrator(res,u,frozen)}
                    bundle['scores']=scores
                    cache[f'{arm}_residual']=res
                    for label in ['is_corrupt','is_rare','is_dense']:
                        cache[f'{arm}_{label}']=getattr(lab,label)
                    for cal,score in scores.items():
                        cache[f'{arm}_{cal}']=score
                        if variant=='baseline' and seed==2026:
                            assert np.array_equal(score,old[f'{arm}_score_{cal}'])
                        rows.append(metric_rows(score,lab.is_rare,lab.is_corrupt,lab.is_dense,u,
                            dict(design='rebuilt_placement',task=task,seed=seed,variant=variant,calibration=cal,arm=arm),api))
                np.savez_compressed(taskdir/f'{variant}_c{seed}.npz',**cache)
                if variant=='baseline':baseline_bundles[seed]=pair
                write_json(out/'PROGRESS.json',dict(updated_at_utc=now(),stage='rebuilt_placement',task=task,variant=variant,seed=seed,rows=len(rows),elapsed_seconds=time.monotonic()-started))
                csv_write(out/'metrics.csv',rows)
                print('CELL',task,variant,seed,'elapsed',round(time.monotonic()-started,1),flush=True)
        for seed,pair in baseline_bundles.items():
            priority=np.random.default_rng(500000+seed).permutation(len(features))
            for arm,bundle in pair.items():
                corrupt=bundle['lab'].is_corrupt
                baserec,basedense=cohort_reselection(coords['baseline'],corrupt,priority)
                for variant,*_ in VARIANTS:
                    u=coords[variant];rec,dense=cohort_reselection(u,corrupt,priority)
                    counts.append(dict(task=task,seed=seed,arm=arm,variant=variant,
                        rec_n=int(rec.sum()),dec_n=int((dense&corrupt).sum()),
                        rec_jaccard=float((rec&baserec).sum()/(rec|baserec).sum()),
                        dec_jaccard=float((dense&basedense&corrupt).sum()/((dense|basedense)&corrupt).sum())))
                    for cal,score in bundle['scores'].items():
                        rows.append(metric_rows(score,rec,corrupt,dense,u,
                            dict(design='fixed_score_regrouping',task=task,seed=seed,variant=variant,calibration=cal,arm=arm),api))
        csv_write(out/'metrics.csv',rows);csv_write(out/'cohort_stability.csv',counts)
        print('TASK_COMPLETE',task,flush=True)
    diffs,summary=summarize(rows)
    assert len(rows)==3*7*3*2*4*2
    csv_write(out/'paired_differences.csv',diffs);csv_write(out/'summary.csv',summary)
    write_json(out/'summary.json',dict(rows=len(rows),summaries=summary,
        scope=protocol['scope']))
    write_json(out/'COMPLETE.json',dict(completed_at_utc=now(),rows=len(rows),rebuilt_cells=63,fixed_regrouping_cells=63,
        elapsed_seconds=time.monotonic()-started))


if __name__=='__main__':
    main()
