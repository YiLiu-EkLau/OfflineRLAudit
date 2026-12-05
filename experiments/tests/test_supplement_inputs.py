"""Regression checks for supplementary inputs and shared metric loading."""
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def module(relative):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def cache_fixture(directory):
    cache = module('experiments/support_sensitivity/score_cache.py')
    n = 1000
    support = np.linspace(0, 1, n)
    values = dict(support=support, residual_clean=support)
    for arm in cache.ARMS:
        values[f'residual_{arm}'] = support
        values[f'{arm}_is_corrupt'] = np.arange(n) < 120
        values[f'{arm}_is_rare'] = np.arange(n) >= 920
        values[f'{arm}_is_dense'] = support <= .75
        for cal in cache.CALIBRATIONS:
            values[f'{arm}_score_{cal}'] = support
    np.savez(directory/'hopper_scores_c2026_s0.npz', **values)
    settings = dict(task='hopper', n=n, smoke=True,
                    config=dict(folds=3, epochs=1, detector_seed=0,
                                placement_seed=2026, perturbation_seed=9001, caliper=.0025))
    (directory/'hopper_runtime.json').write_text(json.dumps(settings), encoding='utf-8')
    return cache, values


def test_incomplete_task_cache_is_rejected(tmp_path):
    cache, _ = cache_fixture(tmp_path)
    cache.load_score_cache(tmp_path, 'hopper', smoke=True)
    with pytest.raises(FileNotFoundError, match='halfcheetah'):
        cache.load_score_cache(tmp_path, 'halfcheetah', smoke=True)


def test_missing_score_is_rejected(tmp_path):
    cache, values = cache_fixture(tmp_path)
    del values['random_global_score_clean_frozen_conditional']
    np.savez(tmp_path/'hopper_scores_c2026_s0.npz', **values)
    with pytest.raises(ValueError, match='missing arrays'):
        cache.load_score_cache(tmp_path, 'hopper', smoke=True)


def test_smoke_cache_cannot_enter_formal_analysis(tmp_path):
    cache, _ = cache_fixture(tmp_path)
    with pytest.raises(ValueError, match='fitting settings'):
        cache.load_score_cache(tmp_path, 'hopper')


def test_cache_rejects_nonfinite_scores(tmp_path):
    cache, values = cache_fixture(tmp_path)
    values['random_global_score_raw_residual'] = values['support'].copy()
    values['random_global_score_raw_residual'][0] = np.nan
    np.savez(tmp_path/'hopper_scores_c2026_s0.npz', **values)
    with pytest.raises(ValueError, match='nonfinite'):
        cache.load_score_cache(tmp_path, 'hopper', smoke=True)


def test_preparation_loads_shared_metric_module():
    stress = module('experiments/stress/run_stress.py')
    api = stress.load_api(ROOT)
    np.testing.assert_allclose(api['randomized_top_budget'](np.array([0., 1., 1., 2.]), .5), [0., .5, .5, 1.])
    assert api['_binary_auc'](np.ones(4), np.array([0, 0, 1, 1])) == .5
    assert np.isfinite(api['robust_scale'](np.arange(10))).all()


def test_support_summary_requires_the_complete_matrix(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'experiments/support_sensitivity'))
    sweep = module('experiments/support_sensitivity/run_support_conclusions.py')
    fields = ['design', 'task', 'seed', 'variant', 'calibration', 'arm']
    cells = itertools.product(['fixed_score_regrouping', 'rebuilt_placement'], sweep.TASKS,
                              sweep.SEEDS, [v[0] for v in sweep.VARIANTS], sweep.CALIBRATIONS,
                              ['dense_support', 'random_global'])
    rows = [dict(zip(fields, cell), pooled_auc=.5, fir_b0_12=0.) for cell in cells]
    for row in rows:
        row.update({'fir_b0.12': .1, 'recall_b0.12': .2, 'recall_fir0.10': .3})
    differences, summary = sweep.summarize(rows)
    assert len(differences) == 504 and len(summary) == 224
    with pytest.raises(ValueError, match='incomplete or duplicated'):
        sweep.summarize(rows[:-8])
    with pytest.raises(ValueError, match='incomplete or duplicated'):
        sweep.summarize(rows + [rows[0]])


@pytest.mark.parametrize('ties', [False, True])
def test_fast_threshold_matches_shared_metrics(ties):
    scan = module('experiments/threshold/run_threshold_scan.py')
    fast = module('experiments/threshold/threshold_fast.py')
    api = scan.load_metrics(ROOT/'score_iql_bench/_metrics.py')
    scan.check_metrics(api)
    rng = np.random.default_rng(801)
    n = 1000
    score = rng.integers(0, 5, n).astype(float) if ties else rng.normal(size=n)
    support = rng.random(n)
    corrupt = rng.random(n) < .12
    measure = fast.make_measure(api, scan.BUDGETS)
    for rq in [.45, .55, .65]:
        for dq in [.65, .75, .85]:
            rec = ~corrupt & (support >= rq)
            dec = corrupt & (support <= dq)
            context = dict(task='hopper', seed=2026, arm='dense_support', calibration='raw_residual', design='all_eligible', rq=rq, dq=dq)
            expected = scan.measure(api, score, rec, dec, support, corrupt, context)
            actual = measure(api, score, rec, dec, support, corrupt, context)
            for key, value in actual.items():
                if key in context or value is None:
                    assert value == expected[key]
                else:
                    assert value == pytest.approx(expected[key], abs=1e-12)
