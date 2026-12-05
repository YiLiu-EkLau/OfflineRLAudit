"""Read the paired score caches shared by supplementary experiments."""
import json
from pathlib import Path

import numpy as np

TASKS = ('hopper', 'halfcheetah', 'walker2d')
ARMS = ('dense_support', 'random_global')
CALIBRATIONS = ('raw_residual', 'armwise_conditional', 'shared_conditional', 'clean_frozen_conditional')


def load_score_cache(directory, task, *, smoke=False):
    """Validate arrays and fitting settings before reusing fitted scores.

    The companion runtime JSON is written by run_audit_runtime.py. It records
    the fitting settings; the NPZ holds the numeric data used downstream.
    """
    directory = Path(directory)
    path = directory / f'{task}_scores_c2026_s0.npz'
    settings_path = directory / f'{task}_runtime.json'
    if not path.is_file() or not settings_path.is_file():
        raise FileNotFoundError(f'Need {path} and {settings_path}; run run_audit_runtime.py first')
    settings = json.loads(settings_path.read_text(encoding='utf-8'))
    expected = dict(folds=3, detector_seed=0, placement_seed=2026, perturbation_seed=9001, caliper=.0025)
    if not smoke:
        expected['epochs'] = 10
    if settings.get('task') != task or any(settings.get('config', {}).get(k) != v for k, v in expected.items()):
        raise ValueError(f'Incompatible score-cache fitting settings: {settings_path}')
    if not smoke and (settings.get('n') != 100000 or settings.get('smoke', False)):
        raise ValueError(f'Formal analysis requires 100000-row, 10-epoch caches: {path}')
    with np.load(path, allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    required = {'support', 'residual_clean'}
    for arm in ARMS:
        required.add(f'residual_{arm}')
        required.update(f'{arm}_{label}' for label in ('is_rare', 'is_dense', 'is_corrupt'))
        required.update(f'{arm}_score_{cal}' for cal in CALIBRATIONS)
    missing = required - arrays.keys()
    if missing:
        raise ValueError(f'{path}: missing arrays {sorted(missing)}')
    n = settings.get('n')
    for key in required:
        value = arrays[key]
        if value.shape != (n,) or not np.isfinite(value).all():
            raise ValueError(f'{path}: invalid shape or nonfinite values in {key}')
        if '_is_' in key and value.dtype != np.bool_:
            raise ValueError(f'{path}: {key} must be a Boolean mask')
        if (key == 'support' or '_score_' in key) and ((value < 0).any() or (value > 1).any()):
            raise ValueError(f'{path}: {key} must lie in [0, 1]')
    for arm in ARMS:
        rare, corrupt, dense = (arrays[f'{arm}_{key}'] for key in ('is_rare', 'is_corrupt', 'is_dense'))
        if rare.sum() != int(.08*n) or corrupt.sum() != int(.12*n) or (rare & corrupt).any() or not (dense & corrupt).any():
            raise ValueError(f'{path}: inconsistent REC/corruption labels for {arm}')
        support = arrays['support']
        if not np.array_equal(dense, support <= np.quantile(support, .75)) or np.any(rare & (support < np.quantile(support, .55))):
            raise ValueError(f'{path}: cohort masks disagree with the saved support coordinate')
        if arm == 'dense_support' and np.any(corrupt & ~dense):
            raise ValueError(f'{path}: dense placement contains corruption outside its support pool')
    return arrays
