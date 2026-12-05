"""Measure audit stages and save fitted scores for later experiments."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import time
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import scipy


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out-dir', type=Path, default=Path('results/runtime'))
    p.add_argument('--tasks', nargs='+', default=['hopper', 'halfcheetah', 'walker2d'])
    p.add_argument('--device', default='cuda')
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--smoke', action='store_true', help='Allow reduced data/epochs for execution checks; caches are not formal results')
    args = p.parse_args()
    if args.epochs < 1 or args.threads < 1:
        p.error('--epochs and --threads must be positive')
    if args.epochs != 10 and not args.smoke:
        p.error('Nonstandard epochs require --smoke')
    import torch
    from score_iql_bench.detectors import (
        _binary_auc, apply_conditional_rank_calibrator, conditional_z_score,
        crossfit_reward_residual, detector_report, fit_conditional_rank_calibrator,
        knn_support_score, matching_balance_report, robust_scale,
    )
    from score_iql_bench.npz_corruption import load_npz_dict, make_support_corruption
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    if args.device == 'cuda':
        assert torch.cuda.is_available(), 'CUDA required; refuse silent CPU fallback'
        a = torch.randn((128, 128), device='cuda')
        for _ in range(10):
            a @ a
        torch.cuda.synchronize()
    def timed(fn):
        if args.device == 'cuda': torch.cuda.synchronize()
        start = time.perf_counter()
        value = fn()
        if args.device == 'cuda': torch.cuda.synchronize()
        return value, time.perf_counter() - start

    environment = dict(python=platform.python_version(), numpy=np.__version__,
                       scipy=scipy.__version__, torch=torch.__version__,
                       cuda=torch.version.cuda, device=args.device,
                       gpu=torch.cuda.get_device_name(0) if args.device == 'cuda' else None,
                       torch_threads=torch.get_num_threads(),
                       knn_query_workers=-1,
                       affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None)
    records = []
    for task in args.tasks:
        path = args.data_dir / f'{task}_medium-v2_official_100k.npz'
        print('START', task, flush=True)
        clean, load_seconds = timed(lambda: load_npz_dict(str(path)))
        features = np.concatenate([clean['observations'], clean['actions']], axis=1).astype(np.float32)
        if len(features) < 1000 or (len(features) != 100000 and not args.smoke):
            raise ValueError('Need 100000 rows for formal caches, or at least 1000 rows with --smoke')
        support, support_seconds = timed(lambda: knn_support_score(features, k=20))
        timing = dict(load_seconds=load_seconds, support_seconds=support_seconds)
        arms = {}
        for arm in ['dense_support', 'random_global']:
            arms[arm], timing[f'prepare_{arm}_seconds'] = timed(lambda arm=arm: make_support_corruption(
                clean, rare_frac=.08, dense_corrupt_frac=.12,
                rare_support_q=.55, dense_support_q=.75, support_k=20,
                support_feature_mode='state_action', action_corruption='none',
                reward_corruption='symmetric_shift', reward_boost=.1, reward_noise=.05,
                corruption_selection=arm, seed=2026, placement_seed=2026,
                perturbation_seed=9001, precomputed_support=support))
        shifts = [np.sort((d['rewards'] - clean['rewards'])[lab.is_corrupt]) for d, lab in arms.values()]
        assert np.allclose(shifts[0], shifts[1], atol=2e-6), 'Perturbation multisets differ'
        residuals = {}
        for name, rewards in [('clean', clean['rewards'])] + [(name, d['rewards']) for name, (d, _) in arms.items()]:
            residuals[name], timing[f'fit_{name}_seconds'] = timed(lambda rewards=rewards: crossfit_reward_residual(
                features, rewards, folds=3, epochs=args.epochs, seed=0, device=args.device))
            assert np.all(np.isfinite(residuals[name]))
            print('FIT_DONE', task, name, timing[f'fit_{name}_seconds'], flush=True)
        calibrators, timing['fit_calibration_maps_seconds'] = timed(lambda: {
            'shared_conditional': fit_conditional_rank_calibrator(
                np.concatenate([residuals['dense_support'], residuals['random_global']]),
                np.concatenate([support, support]), bins=10),
            'clean_frozen_conditional': fit_conditional_rank_calibrator(residuals['clean'], support, bins=10)})
        reports, balance_reports = {}, {}
        cache = {'support': support, **{f'residual_{k}': v for k, v in residuals.items()}}
        for name, (data, labels) in arms.items():
            def get_scores():
                return {'raw_residual': robust_scale(residuals[name]),
                        'armwise_conditional': conditional_z_score(residuals[name], support, bins=10),
                        **{key: apply_conditional_rank_calibrator(residuals[name], support, cal)
                           for key, cal in calibrators.items()}}
            scores, timing[f'apply_calibration_{name}_seconds'] = timed(get_scores)
            for key, value in scores.items(): cache[f'{name}_score_{key}'] = value
            for key in ['is_rare', 'is_corrupt', 'is_dense']: cache[f'{name}_{key}'] = getattr(labels, key)
            def report(selected):
                return detector_report(selected, labels.is_rare, labels.is_corrupt, labels.is_dense,
                                       support_score=support, support_match_mode='caliper', support_match_caliper=.0025)
            reports[name], timing[f'all_four_score_audits_{name}_seconds'] = timed(lambda: report(scores))
            pool_times, audit_times, calibration_times = [], [], []
            for _ in range(3):
                _, elapsed = timed(lambda: _binary_auc(scores['armwise_conditional'], labels.is_corrupt))
                pool_times.append(elapsed)
                _, elapsed = timed(lambda: report({'armwise_conditional': scores['armwise_conditional']}))
                audit_times.append(elapsed)
                _, elapsed = timed(lambda: conditional_z_score(residuals[name], support, bins=10))
                calibration_times.append(elapsed)
            timing[f'pooled_auc_{name}_seconds_median'] = float(np.median(pool_times))
            timing[f'full_metrics_{name}_seconds_median'] = float(np.median(audit_times))
            timing[f'armwise_calibration_{name}_seconds_median'] = float(np.median(calibration_times))
            timing[f'metric_timing_repeats_{name}'] = {'pooled': pool_times, 'audit': audit_times, 'calibration': calibration_times}
            balance_reports[name], timing[f'balance_{name}_seconds'] = timed(lambda: matching_balance_report(
                support, labels.is_rare & ~labels.is_corrupt, labels.is_dense & labels.is_corrupt,
                caliper=.0025, covariates={'state': clean['observations'], 'clean_reward': clean['rewards']}))
        common_fit = timing['fit_dense_support_seconds'] + timing['fit_random_global_seconds']
        pool = sum(timing[f'pooled_auc_{name}_seconds_median'] for name in arms)
        full = sum(timing[f'full_metrics_{name}_seconds_median'] for name in arms)
        cond = sum(timing[f'armwise_calibration_{name}_seconds_median'] for name in arms)
        bal = sum(timing[f'balance_{name}_seconds'] for name in arms)
        shared_score_construction = common_fit + support_seconds + cond
        comparison = {
            'paired_score_fitting_seconds': common_fit,
            'paired_pooled_auc_only_seconds': pool,
            'paired_full_audit_metrics_seconds': full,
            'paired_balance_seconds': bal,
            'shared_armwise_score_construction_seconds': shared_score_construction,
            'pooled_pipeline_same_score_plus_auc_seconds': shared_score_construction + pool,
            'audit_pipeline_fit_plus_support_calibration_metrics_balance_seconds': common_fit + support_seconds + cond + full + bal,
            'audit_pipeline_with_support_cached_seconds': common_fit + cond + full + bal,
            'pooled_pipeline_with_support_cached_seconds': common_fit + cond + pool,
            'postprocessing_only_ratio': full / pool,
            'end_to_end_ratio_including_score_fitting': (shared_score_construction + full + bal) / (shared_score_construction + pool),
            'extra_clean_reference_fit_for_calibration_control_seconds': timing['fit_clean_seconds'],
        }
        record = {'task': task, 'n': len(features), 'smoke': args.smoke,
                  'environment': environment, 'config': {'folds': 3, 'epochs': args.epochs, 'detector_seed': 0,
                  'placement_seed': 2026, 'perturbation_seed': 9001, 'caliper': .0025},
                  'timing': timing, 'comparison': comparison, 'arms': reports, 'balance': balance_reports,
                  'scope': 'One training timing run per task; postprocessing median of 3 repeats. Same fitted residuals across calibrations. '
                  'Excludes imports, warmup, download, disk I/O and corruption generation from pipeline comparison. '
                  'Both pipeline costs construct the same armwise conditional scores, including support and calibration on both sides. '
                  'Clean-reference fit is extra only for the clean-frozen control. Fixed-FIR is an oracle benchmark operating point.'}
        np.savez_compressed(args.out_dir / f'{task}_scores_c2026_s0.npz', **cache)
        (args.out_dir / f'{task}_runtime.json').write_text(json.dumps(record, indent=2) + '\n')
        records.append(record)
        print('TASK_COMPLETE', task, json.dumps(comparison), flush=True)
    (args.out_dir / 'runtime_summary.json').write_text(json.dumps(records, indent=2) + '\n')
    with (args.out_dir / 'runtime_summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['task', *records[0]['comparison']])
        writer.writeheader()
        for record in records: writer.writerow({'task': record['task'], **record['comparison']})
    (args.out_dir / 'COMPLETE').write_text('completed\n')


if __name__ == '__main__':
    main()
