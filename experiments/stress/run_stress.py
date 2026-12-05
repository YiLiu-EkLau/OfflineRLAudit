"""Observed-feature corruption stress experiment.

The simulator and evaluator use clean reference values and corruption labels.
observed_pipeline() fits support and transition residuals from recorded s,a,s'.
"""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback
from datetime import datetime, timezone
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, rankdata, ks_2samp

TASKS = ['hopper', 'halfcheetah', 'walker2d']
CHANNELS = ['action', 'state', 'next_state', 'joint']
RATES = [.12, .30, .50]
SEEDS = [20261101, 20261102, 20261103]
METHODS = ['transition_raw', 'transition_conditional', 'transition_support_mix']
STAGES = ['oracle_reference', 'fixed_cohort_rematch', 'observed_recohort']
API_NAMES = ['robust_scale', 'fit_conditional_rank_calibrator',
             'apply_conditional_rank_calibrator', '_binary_auc',
             '_caliper_matched_pairs', '_paired_concordance',
             'randomized_top_budget', 'randomized_fixed_fir']


def utc():
    return datetime.now(timezone.utc).isoformat()


def native(x):
    if isinstance(x, dict):
        return {str(k): native(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [native(v) for v in x]
    if isinstance(x, np.ndarray):
        return native(x.tolist())
    if isinstance(x, np.generic):
        return native(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(native(data), indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def freeze(path, data):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != native(data):
            raise RuntimeError('Frozen protocol changed: ' + str(path))
    else:
        write_json(path, data)


def write_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows([native(row) for row in rows])


def load_api(root):
    module_dir = Path(root) / 'score_iql_bench'
    spec = importlib.util.spec_from_file_location('supplement_metrics', module_dir/'_metrics.py')
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    return {name: getattr(metrics, name) for name in API_NAMES}


def support_coordinate(states, actions, robust_scale, workers):
    """Original 21st nonself neighbor, 8D QR projection, own-batch scaling."""
    x = np.concatenate([states, actions], axis=1).astype(np.float32)
    x = (x - x.mean(0, keepdims=True)) / (x.std(0, keepdims=True) + 1e-6)
    if x.shape[1] > 8:
        matrix = np.random.default_rng(0).normal(size=(x.shape[1], 8)).astype(np.float32)
        matrix, _ = np.linalg.qr(matrix)
        x = (x @ matrix[:, :8]).astype(np.float32)
    k = min(20, len(x) - 2)
    distances, _ = cKDTree(x).query(x, k=min(k + 2, len(x)), workers=workers)
    return robust_scale(np.log1p(distances[:, k + 1].astype(np.float32)))


def crossfit_transition_residual(observed, epochs=10, seed=7103, device='cuda', folds=3):
    """Held-out L1 residual predicting normalized s' from normalized (s,a).

    Every normalizer is fitted on observed training rows of that fold. s and s'
    corruption are independent record errors. Each row supplies its recorded
    successor for the transition-consistency model.
    """
    import torch
    from torch import nn
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    x = np.concatenate([observed['observations'], observed['actions']], 1).astype(np.float32)
    y = np.asarray(observed['next_observations'], np.float32)
    fold_ids = np.empty(len(x), np.int64)
    for fold, idx in enumerate(np.array_split(np.random.default_rng(seed).permutation(len(x)), folds)):
        fold_ids[idx] = fold
    result = np.empty(len(x), np.float32)
    normalizers = []
    for fold in range(folds):
        train = fold_ids != fold
        held = ~train
        xm, xs = x[train].mean(0), x[train].std(0) + 1e-6
        ym, ys = y[train].mean(0), y[train].std(0) + 1e-6
        normalizers.append(dict(fold=fold, train_n=int(train.sum()), held_n=int(held.sum()),
            x_mean=xm, x_std=xs, y_mean=ym, y_std=ys))
        torch.manual_seed(seed + fold)
        model = nn.Sequential(nn.Linear(x.shape[1], 128), nn.SiLU(), nn.Linear(128, 128),
                              nn.SiLU(), nn.Linear(128, y.shape[1])).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        xt = torch.as_tensor((x[train] - xm) / xs, device=device)
        yt = torch.as_tensor((y[train] - ym) / ys, device=device)
        for _ in range(epochs):
            order = torch.randperm(len(xt), device=device)
            for start in range(0, len(xt), 512):
                idx = order[start:start + 512]
                loss = nn.functional.huber_loss(model(xt[idx]), yt[idx], delta=1.)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            xh = torch.as_tensor((x[held] - xm) / xs, device=device)
            yh = torch.as_tensor((y[held] - ym) / ys, device=device)
            result[held] = (model(xh) - yh).abs().mean(-1).cpu().numpy()
        del model, opt, xt, yt
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite observed residual')
    return result, normalizers


def observed_pipeline(observed, api, workers, epochs, device):
    # Fit support and transition residuals from observed arrays.
    u = support_coordinate(observed['observations'], observed['actions'], api['robust_scale'], workers)
    residual, normalizers = crossfit_transition_residual(observed, epochs, device=device)
    return u, residual, normalizers


def conditions():
    main = [dict(task=t, channel=c, rate=r, seed=s, strength=1., panel='main')
            for t in TASKS for c in CHANNELS for r in RATES for s in SEEDS]
    anchors = [dict(task='hopper', channel=c, rate=.30, seed=s, strength=a, panel='strength_anchor')
               for c in ['action', 'joint'] for s in SEEDS for a in [.5, 2.]]
    return main + anchors


def cell_key(c):
    return '{task}_{channel}_r{rate:.2f}_a{strength:.2f}_s{seed}'.format(**c)


def simulated_pair(clean, u, c):
    """Paired standardized perturbations with action clipping.

    Both arms use the same noise array before action clipping. Diagnostics
    report the realized errors and clipping fractions for each placement.
    """
    n = len(u)
    m = int(round(n * c['rate']))
    dense_idx = np.flatnonzero(u <= np.quantile(u, .75))
    if m > len(dense_idx):
        raise ValueError('Insufficient dense candidates for the requested corruption rate')
    rng = np.random.default_rng(c['seed'])
    random_idx = rng.choice(n, m, replace=False)
    dense_order = np.random.default_rng(c['seed']).permutation(dense_idx)[:m]
    noise_rng = np.random.default_rng(c['seed'] + 100000)
    channels = {'action': ['actions'], 'state': ['observations'],
                'next_state': ['next_observations'],
                'joint': ['observations', 'actions', 'next_observations']}[c['channel']]
    noise = {key: noise_rng.normal(size=(m, clean[key].shape[1])).astype(np.float32)
             for key in channels}
    pair = {}
    for arm, idx in [('random_global', random_idx), ('dense_support', dense_order)]:
        observed = {key: np.asarray(clean[key], np.float32).copy()
                    for key in ['observations', 'actions', 'next_observations']}
        labels = np.zeros(n, bool)
        labels[idx] = True
        diagnostics = {}
        for key in channels:
            std = np.asarray(clean[key], np.float32).std(0) + 1e-6
            delta = noise[key] * std * c['strength']
            proposed = observed[key][idx] + delta
            clipped = np.clip(proposed, -1., 1.) if key == 'actions' else proposed
            observed[key][idx] = clipped
            actual = (clipped - np.asarray(clean[key])[idx]) / std
            diagnostics[key] = dict(proposed_rms_sd=float(np.sqrt(np.mean((delta / std) ** 2))),
                realized_rms_sd=float(np.sqrt(np.mean(actual ** 2))),
                component_clip_fraction=float(np.mean(clipped != proposed)),
                zero_change_row_fraction=float(np.mean(np.all(actual == 0., axis=1))))
        pair[arm] = dict(observed=observed, corrupt=labels, diagnostics=diagnostics)
    return pair


def evaluator_cohorts(u, corrupt, priority):
    rare_pool = u >= np.quantile(u, .55)
    dense_pool = u <= np.quantile(u, .75)
    eligible = rare_pool & ~corrupt
    selected = priority[eligible[priority]][:int(.08 * len(u))]
    rec = np.zeros(len(u), bool)
    rec[selected] = True
    dec = dense_pool & corrupt
    return rec, dec, rare_pool, dense_pool


def group_compare(reference, observed):
    inter = int((reference & observed).sum())
    union = int((reference | observed).sum())
    return dict(jaccard=inter / max(union, 1), precision=inter / max(int(observed.sum()), 1),
                recall=inter / max(int(reference.sum()), 1),
                symmetric_difference_fraction=float(np.mean(reference != observed)))


def rank_correlation(x, y):
    if np.array_equal(x, y):
        return 1.
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(spearmanr(x, y).statistic)


def coordinate_diagnostics(u_ref, u_obs, corrupt, groups_ref, groups_obs):
    rec0, dec0, rare0, dense0 = groups_ref
    rec1, dec1, rare1, dense1 = groups_obs
    percentile = rankdata(u_ref, method='average') / len(u_ref)
    out = dict(spearman_all=rank_correlation(u_ref, u_obs),
        spearman_corrupt=rank_correlation(u_ref[corrupt], u_obs[corrupt]),
        spearman_clean=rank_correlation(u_ref[~corrupt], u_obs[~corrupt]),
        observed_rare_pool_corrupt_fraction=float(corrupt[rare1].mean()),
        observed_dense_pool_corrupt_fraction=float(corrupt[dense1].mean()))
    for name, a, b in [('rec', rec0, rec1), ('dec', dec0, dec1),
                       ('rare_pool', rare0, rare1), ('dense_pool', dense0, dense1),
                       ('rare_clean_pool', rare0 & ~corrupt, rare1 & ~corrupt)]:
        out.update({name + '_' + k: v for k, v in group_compare(a, b).items()})
    for name, q, a, b in [('rare', .55, rare0, rare1), ('dense', .75, dense0, dense1)]:
        band = np.abs(percentile - q) <= .025
        out[name + '_boundary_flip_rate'] = float(np.mean(a[band] != b[band])) if band.any() else None
    return out


def make_scores(residual, support, api):
    raw = api['robust_scale'](residual)
    # Use the observed-batch CDF with right-continuous handling of ties.
    cal = api['fit_conditional_rank_calibrator'](residual, support, bins=10)
    cond = api['apply_conditional_rank_calibrator'](residual, support, cal)
    return dict(transition_raw=raw, transition_conditional=cond,
                transition_support_mix=(.5 * cond + .5 * support).astype(np.float32))


def fixed_fir_phi(score, negatives, target=.10):
    """Tie-neutral rule fitted to the evaluator REC group."""
    if not negatives.any():
        return None
    neg = np.asarray(score)[negatives]
    target_n = target * len(neg)
    boundary = np.sort(neg)[::-1][int(np.ceil(target_n)) - 1]
    fraction = (target_n - np.sum(neg > boundary)) / np.sum(neg == boundary)
    return np.where(score > boundary, 1., np.where(score == boundary, fraction, 0.))


def matching_info(u, rec, dec, api):
    ri, di = api['_caliper_matched_pairs'](u, rec, dec, caliper=.0025)
    reasons = []
    if int(rec.sum()) != int(.08 * len(u)):
        reasons.append('insufficient_rare_clean_candidates')
    if dec.sum() < 100:
        reasons.append('fewer_than_100_DEC')
    if len(ri) < 500:
        reasons.append('fewer_than_500_matched_pairs')
    retention = len(ri) / max(1, min(int(rec.sum()), int(dec.sum())))
    if retention < .10:
        reasons.append('matched_retention_below_10pct')
    smd = ks = maxgap = None
    if len(ri):
        a, b = u[ri].astype(float), u[di].astype(float)
        smd = float(abs(a.mean() - b.mean()) / max(np.sqrt(.5 * (a.var() + b.var())), 1e-12))
        ks = float(ks_2samp(a, b, method='asymp').statistic)
        maxgap = float(np.max(np.abs(a - b)))
        if smd > .10:
            reasons.append('support_SMD_above_0p10')
        if ks > .10:
            reasons.append('support_KS_above_0p10')
        if maxgap > .0025 + 1e-10:
            reasons.append('caliper_exceeded')
    return ri, di, dict(matched_pairs=len(ri), matched_retention=retention,
        support_smd=smd, support_ks=ks, max_pair_support_gap=maxgap,
        gate_pass=not reasons, gate_reasons=';'.join(reasons))


def metric_row(score, rec, dec, oracle_rec, oracle_dec, corrupt, ri, di, api):
    phi = api['randomized_top_budget'](score, .12)
    row = dict(rec_n=int(rec.sum()), dec_n=int(dec.sum()), corrupt_n=int(corrupt.sum()),
               pooled_auc=float(api['_binary_auc'](score, corrupt)),
               budget_realized=float(phi.mean()))
    for name, mask in [('fir_b012', rec), ('recall_b012', dec),
                        ('oracle_fir_b012', oracle_rec), ('oracle_recall_b012', oracle_dec)]:
        row[name] = float(phi[mask].mean()) if mask.any() else None
    fixed = fixed_fir_phi(score, rec)
    for name, mask in [('fir_at_fir010', rec), ('recall_fir010', dec),
                        ('oracle_fir_at_observed_fir010', oracle_rec),
                        ('oracle_recall_at_observed_fir010', oracle_dec)]:
        row[name] = float(fixed[mask].mean()) if fixed is not None and mask.any() else None
    for name, left, right in [('fir_b012_error', 'fir_b012', 'oracle_fir_b012'),
                               ('recall_b012_error', 'recall_b012', 'oracle_recall_b012'),
                               ('fir010_budget_error', 'oracle_fir_at_observed_fir010', 'fir_at_fir010'),
                               ('recall_fir010_error', 'recall_fir010', 'oracle_recall_at_observed_fir010')]:
        row[name] = row[left] - row[right] if row[left] is not None and row[right] is not None else None
    row['matched_concordance'] = api['_paired_concordance'](score, ri, di) if len(ri) else None
    if len(ri):
        ix = np.r_[ri, di]
        labels = np.r_[np.zeros(len(ri), bool), np.ones(len(di), bool)]
        row['matched_auc'] = api['_binary_auc'](score[ix], labels)
    else:
        row['matched_auc'] = None
    return row


def ranking_agreement(a, b):
    # Preserve ties when comparing ranks.
    if any(v is None for v in a + b):
        return None
    same = []
    for i in range(len(a)):
        for j in range(i):
            same.append(int(np.sign(a[i] - a[j]) == np.sign(b[i] - b[j])))
    return float(np.mean(same))


def evaluate_arm(c, arm, u_ref, u_obs, residual, corrupt, api):
    priority = np.random.default_rng(c['seed'] + 200000).permutation(len(u_ref))
    g0 = evaluator_cohorts(u_ref, corrupt, priority)
    g1 = evaluator_cohorts(u_obs, corrupt, priority)
    ref_scores, obs_scores = make_scores(residual, u_ref, api), make_scores(residual, u_obs, api)
    rows = []
    stages = {'oracle_reference': (u_ref, g0, ref_scores),
              'fixed_cohort_rematch': (u_obs, g0, ref_scores),
              'observed_recohort': (u_obs, g1, obs_scores)}
    for stage, (u, groups, scores) in stages.items():
        rec, dec, _, _ = groups
        ri, di, info = matching_info(u, rec, dec, api)
        for method, score in scores.items():
            rows.append(dict(c, arm=arm, stage=stage, method=method, **info,
                **metric_row(score, rec, dec, g0[0], g0[1], corrupt, ri, di, api)))
    obs = [r for r in rows if r['stage'] == 'observed_recohort']
    ref = [r for r in rows if r['stage'] == 'oracle_reference']
    diagnostics = dict(c, arm=arm, **coordinate_diagnostics(u_ref, u_obs, corrupt, g0, g1),
        method_rank_agreement_fir010=ranking_agreement([r['recall_fir010'] for r in ref],
                                                       [r['recall_fir010'] for r in obs]),
        method_rank_agreement_b012=ranking_agreement([r['recall_b012'] for r in ref],
                                                     [r['recall_b012'] for r in obs]),
        # Same observed score and same operating rule isolate cohort reporting errors.
        observed_vs_oracle_same_rule_rank_agreement=ranking_agreement(
            [r['oracle_recall_at_observed_fir010'] for r in obs], [r['recall_fir010'] for r in obs]))
    return rows, diagnostics


def summarize(out, protocol):
    out = Path(out)
    rows, diagnostics, failures = [], [], []
    for c in protocol['conditions']:
        for arm in ['random_global', 'dense_support']:
            folder = out / 'cells' / cell_key(c) / arm
            result = folder / 'result.json'
            if result.exists():
                data = json.loads(result.read_text(encoding='utf-8'))
                rows += data['metrics']
                diagnostics.append(data['diagnostics'])
            elif (folder / 'FAILED.json').exists():
                failures.append(dict(c, arm=arm, error=json.loads((folder / 'FAILED.json').read_text())['error']))
    write_csv(out / 'metrics.csv', rows)
    write_csv(out / 'cohort_stability.csv', diagnostics)
    write_csv(out / 'failures.csv', failures)
    summary = []
    grouping = ['panel', 'task', 'channel', 'rate', 'strength']
    groups = list(dict.fromkeys(tuple(c[k] for k in grouping) for c in protocol['conditions']))
    for values in groups:
        context = dict(zip(grouping, values))
        expected = sum(tuple(c[k] for k in grouping) == values for c in protocol['conditions'])
        for arm in ['random_global', 'dense_support']:
            for stage in STAGES:
                for method in METHODS:
                    selected = [r for r in rows if tuple(r[k] for k in grouping) == values
                                and (r['arm'], r['stage'], r['method']) == (arm, stage, method)]
                    row = dict(context, arm=arm, stage=stage, method=method,
                        expected_batches=expected, completed_batches=len(selected),
                        gate_pass_count=sum(r['gate_pass'] for r in selected),
                        gate_pass_fraction_all_expected=sum(r['gate_pass'] for r in selected) / expected)
                    for metric in ['pooled_auc', 'fir_b012', 'recall_b012', 'recall_fir010',
                                   'fir_b012_error', 'recall_b012_error', 'fir010_budget_error',
                                   'recall_fir010_error', 'matched_pairs', 'matched_concordance']:
                        numbers = [r[metric] for r in selected if r.get(metric) is not None]
                        row[metric + '_n'] = len(numbers)
                        row[metric + '_mean'] = float(np.mean(numbers)) if numbers else None
                        row[metric + '_mean_absolute'] = float(np.mean(np.abs(numbers))) if numbers else None
                        row[metric + '_min'] = float(np.min(numbers)) if numbers else None
                        row[metric + '_max'] = float(np.max(numbers)) if numbers else None
                    summary.append(row)
    write_csv(out / 'summary.csv', summary)
    # Paired comparisons are descriptive: post-clip action amplitudes can differ.
    lookup = {(cell_key(r), r['arm'], r['stage'], r['method']): r for r in rows}
    paired = []
    for c in protocol['conditions']:
        for stage in STAGES:
            for method in METHODS:
                d = lookup.get((cell_key(c), 'dense_support', stage, method))
                r = lookup.get((cell_key(c), 'random_global', stage, method))
                if d is None or r is None:
                    continue
                row = dict(c, stage=stage, method=method, both_gates_pass=d['gate_pass'] and r['gate_pass'])
                for metric in ['pooled_auc', 'fir_b012', 'recall_b012', 'recall_fir010', 'matched_concordance']:
                    row[metric + '_dense_minus_random'] = d[metric] - r[metric] if d.get(metric) is not None and r.get(metric) is not None else None
                paired.append(row)
    write_csv(out / 'paired_differences.csv', paired)
    compact = []
    for channel in CHANNELS:
        for rate in RATES:
            group = [d for d in diagnostics if (d['panel'], d['channel'], d['rate']) == ('main', channel, rate)]
            observed = [r for r in rows if (r['panel'], r['channel'], r['rate'], r['stage'], r['method'])
                        == ('main', channel, rate, 'observed_recohort', 'transition_conditional')]
            expected = sum(c['panel'] == 'main' and c['channel'] == channel and c['rate'] == rate
                           for c in protocol['conditions']) * 2
            r = dict(channel=channel, rate=rate, expected_batches=expected, completed_batches=len(group),
                     gate_pass_count=sum(v['gate_pass'] for v in observed))
            for metric in ['spearman_all', 'spearman_corrupt', 'rec_jaccard', 'dec_jaccard',
                           'rare_boundary_flip_rate', 'dense_boundary_flip_rate',
                           'observed_vs_oracle_same_rule_rank_agreement']:
                values = [d[metric] for d in group if d.get(metric) is not None]
                r[metric + '_mean'] = float(np.mean(values)) if values else None
                r[metric + '_min'] = float(np.min(values)) if values else None
            for metric in ['fir_b012_error', 'recall_b012_error', 'fir010_budget_error', 'recall_fir010_error']:
                values = [d[metric] for d in observed if d.get(metric) is not None]
                r[metric + '_MAE'] = float(np.mean(np.abs(values))) if values else None
                r[metric + '_max_absolute'] = float(np.max(np.abs(values))) if values else None
            compact.append(r)
    write_csv(out / 'compact_main_summary.csv', compact)
    magnitude = []
    for c in protocol['conditions']:
        for arm in ['random_global', 'dense_support']:
            path = out / 'cells' / cell_key(c) / arm / 'result.json'
            if path.exists():
                data = json.loads(path.read_text(encoding='utf-8'))
                for channel, values in data['corruption'].items():
                    magnitude.append(dict(c, arm=arm, changed_array=channel, **values))
    write_csv(out / 'realized_corruption_magnitudes.csv', magnitude)
    counts = dict(updated_at_utc=utc(), expected_batches=len(protocol['conditions']) * 2,
                  completed_batches=len(diagnostics), technical_failures=len(failures), metric_rows=len(rows))
    write_json(out / 'SUMMARY.json', counts)
    if counts['completed_batches'] + counts['technical_failures'] == counts['expected_batches']:
        write_json(out / 'COMPLETE.json', dict(counts, all_successful=not failures))
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--task', choices=TASKS)
    parser.add_argument('--max-batches', type=int, help='Run at most this many uncached batches; protocol unchanged')
    parser.add_argument('--summarize-only', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Run a separate 3000-row, 1-epoch smoke experiment')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    api = load_api(args.root)
    protocol = dict(schema=1, experiment='Observed-feature corruption stress',
        conditions=conditions(), n=3000 if args.smoke else 100000, folds=3,
        transition_epochs=1 if args.smoke else 10, model_seed=7103,
        reportable=not args.smoke, workers=args.workers, device=args.device,
        score_methods=METHODS, stages=STAGES, rare_pool_q=.55, dense_pool_q=.75,
        rec_fraction=.08, budget=.12, fixed_fir=.10, support_k=20, projection_dim=8,
        caliper=.0025, gate_min_pairs=500, gate_min_retention=.10,
        gate_min_dec=100, gate_max_smd=.10, gate_max_ks=.10,
        corruption='Independent record errors in selected s/a/s-next columns, Gaussian noise in clean-generator SD units. Joint s and s-next noise independent. Action clips to [-1,1]; intended perturbation arrays paired before clipping, actual amplitudes explicitly reported.',
        observed_only='Support scaling uses the observed batch; transition normalizers use observed training folds. Clean reference values and corruption labels define simulator and evaluator groups.',
        comparison='Same observed-only crossfit transition residual shared across three stages. Oracle stage uses clean reference support in calibration/cohorts/matching. Fixed-cohort rematch changes matching coordinate only. Observed stage refits support/calibration and reconstructs candidate pools; evaluator applies unchanged corruption truth and common priority for REC.',
        next_state='Next-state corruption is a negative control for U(s,a). A crossfit transition model measures the response to corrupted successors.',
        reporting='Fixed-FIR thresholds use evaluator REC groups. Operating-error columns compare the same observed score/rule on observed and reference cohorts. Repetitions use corruption placement/noise seeds on fixed 100k prefixes.')
    freeze(args.out / 'protocol.json', protocol)
    if args.summarize_only:
        print(json.dumps(summarize(args.out, protocol)), flush=True)
        return
    import torch
    torch.set_num_threads(args.workers)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    write_json(args.out / 'ENVIRONMENT.json', dict(updated_at_utc=utc(), python=sys.version,
        numpy=np.__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None))
    nrun = 0
    for task in TASKS:
        if args.task and task != args.task:
            continue
        path = args.root / 'data' / (task + '_medium-v2_official_100k.npz')
        with np.load(path) as data:
            clean = {key: np.asarray(data[key][:protocol['n']], np.float32)
                     for key in ['observations', 'actions', 'next_observations']}
        if len(clean['observations']) != protocol['n']:
            raise ValueError('Unexpected dataset length')
        if np.max(np.abs(clean['actions'])) > 1.00001:
            raise ValueError('Source actions exceed the expected [-1, 1] range')
        clean_cache = args.out / (task + '_reference_support.npz')
        if clean_cache.exists():
            with np.load(clean_cache) as cache:
                u_ref = cache['support'].copy()
        else:
            u_ref = support_coordinate(clean['observations'], clean['actions'], api['robust_scale'], args.workers)
            write_npz(clean_cache, support=u_ref)
        for c in protocol['conditions']:
            if c['task'] != task:
                continue
            pair = simulated_pair(clean, u_ref, c)
            for arm, bundle in pair.items():
                folder = args.out / 'cells' / cell_key(c) / arm
                folder.mkdir(parents=True, exist_ok=True)
                if (folder / 'result.json').exists():
                    continue
                if args.max_batches is not None and nrun >= args.max_batches:
                    print(json.dumps(summarize(args.out, protocol)), flush=True)
                    return
                started = time.monotonic()
                write_json(folder / 'START.json', dict(started_at_utc=utc(), condition=c, arm=arm))
                try:
                    score_cache = folder / 'observed_cache.npz'
                    if score_cache.exists():
                        with np.load(score_cache) as cache:
                            u_obs = cache['support'].copy()
                            residual = cache['residual'].copy()
                            if not np.array_equal(cache['corrupt'], bundle['corrupt']):
                                raise RuntimeError('Cache label mismatch')
                    else:
                        u_obs, residual, norms = observed_pipeline(bundle['observed'], api,
                            args.workers, protocol['transition_epochs'], args.device)
                        write_npz(score_cache, support=u_obs, residual=residual, corrupt=bundle['corrupt'])
                        write_json(folder / 'normalizers.json', norms)
                    if c['channel'] == 'next_state' and not np.array_equal(u_ref, u_obs):
                        raise AssertionError('next-state-only support must be exactly unchanged')
                    rows, diag = evaluate_arm(c, arm, u_ref, u_obs, residual, bundle['corrupt'], api)
                    write_json(folder / 'result.json', dict(condition=c, arm=arm, metrics=rows, diagnostics=diag,
                        corruption=bundle['diagnostics'], completed_at_utc=utc(), seconds=time.monotonic() - started))
                    print('DONE', cell_key(c), arm, 'seconds', round(time.monotonic() - started, 2), flush=True)
                except Exception as exc:
                    write_json(folder / 'FAILED.json', dict(condition=c, arm=arm, failed_at_utc=utc(),
                        error=repr(exc), traceback=traceback.format_exc()))
                    print('FAILED', cell_key(c), arm, repr(exc), flush=True)
                nrun += 1
                write_json(args.out / 'PROGRESS.json', dict(updated_at_utc=utc(), latest=cell_key(c), arm=arm,
                    batches_run_this_invocation=nrun))
            summarize(args.out, protocol)
    print(json.dumps(summarize(args.out, protocol)), flush=True)


if __name__ == '__main__':
    main()
