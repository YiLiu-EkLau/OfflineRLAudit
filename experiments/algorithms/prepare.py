"""Prepare complete trajectories, paired action corruption and the 40-run queue."""
import argparse
import json
from pathlib import Path
import sys
import h5py
import numpy as np
from common import TASKS, SEEDS, freeze, write_json, npz


def immutable_npz(path, **arrays):
    """Preparation retries verify prior arrays instead of rewriting run inputs."""
    if path.exists():
        with np.load(path) as old:
            if set(old.files)!=set(arrays) or any(not np.array_equal(old[k],v) for k,v in arrays.items()):
                raise RuntimeError('Prepared data changed: '+str(path))
    else:
        npz(path,**arrays)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2], help='Package root')
    p.add_argument('--data-dir', type=Path, help='HDF5 directory; default ROOT/data_full')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'stress'))
    import run_stress as stress
    api = stress.load_api(a.root)
    a.out.mkdir(parents=True, exist_ok=True)
    protocol = dict(schema=1, experiment='RDT and RIQL action corruption',
        tasks=TASKS, seeds=SEEDS, data='Complete original HDF5 trajectory prefix ending at or below 100000 tokens.',
        corruption=dict(channel='action_only', rate=.12, strength_sd=1., action_clip=[-1., 1.],
            paired='Identical Gaussian standardized noise arrays before clipping; report realized magnitudes.',
            placements=['random_global', 'dense_support']),
        rdt=dict(updates=100000, repair_start_after=50000, repair_frequency=1,
            architecture='official 128-dim,3layers,1head,seq20', wmse_coef=[1., 1.],
            correct_threshold=[6., 0.], embedding_dropout=.2, action_only_repair=True,
            reward_scale=.001, recalculate_return=False, batch_size=64,
            configuration='Published medium-replay corruption settings applied to the medium 100k trajectory prefix.',
            evaluation_steps=[20000,40000,60000,80000,85000,90000,95000,100000],
            primary_steps=[80000,85000,90000,95000,100000],
            target_return={'hopper':3600, 'walker2d':5000}),
        riql=dict(updates=1000000, num_critics=5, beta=3., expectile=.7,
            sigma={'hopper':.1,'walker2d':.5}, quantile={'hopper':.25,'walker2d':.10},
            batch_size=256, reward_normalization=False,
            state_normalization='observations+next_observations, epsilon1e-3, official convention',
            timeout_rule='Drop timeout transitions for q-learning and preserve row alignment of the remaining labels.',
            evaluation_steps=[200000,400000,600000,800000,850000,900000,950000,1000000],
            primary_steps=[800000,850000,900000,950000,1000000]),
        evaluation=dict(backend='legacy D4RL medium-v2 clean environment', episodes=10,
            seed_rule='training seed+10000+episode; same episodes at each checkpoint',
            endpoint='mean over primary_steps'),
        comparison='24 RDT runs (repair on/off),12 RIQL runs; 4 first-seed clean baseline runs separate from paired corruption comparisons.',
        label_use='Simulator/evaluator groups; RDT training uses attack_mask=-1 and RIQL training uses diagnostic labels=0.')
    freeze(a.out / 'protocol.json', protocol)
    jobs, datasets = [], []
    for task in TASKS:
        data_dir = a.data_dir or a.root / 'data_full'
        source = data_dir / (task + '-medium-v2.hdf5')
        if not source.exists():
            source = data_dir / (task + '_medium-v2.hdf5')
        with h5py.File(source, 'r') as h:
            boundaries = np.asarray(h['terminals'][:100000], bool) | np.asarray(h['timeouts'][:100000], bool)
            if not boundaries.any():
                raise RuntimeError('No complete trajectories: ' + str(source))
            n = int(np.flatnonzero(boundaries)[-1]) + 1
            clean = {key: np.asarray(h[key][:n], np.float32) for key in
                     ['observations','actions','rewards','terminals','timeouts']}
            if 'next_observations' in h:
                clean['next_observations'] = np.asarray(h['next_observations'][:n], np.float32)
            else:
                clean['next_observations'] = np.asarray(h['observations'][1:n+1], np.float32)
        assert len(clean['next_observations']) == n and clean['timeouts'][-1] + clean['terminals'][-1] > 0
        assert np.max(np.abs(clean['actions'])) <= 1.00001
        support = stress.support_coordinate(clean['observations'], clean['actions'], api['robust_scale'], workers=4)
        clean_dir = a.out / 'data' / (task + '_clean')
        clean_dir.mkdir(parents=True, exist_ok=True)
        immutable_npz(clean_dir / 'observed.npz', **clean)
        zeros = np.zeros(n, bool)
        rec, dec, rare, dense = stress.evaluator_cohorts(support, zeros,
            np.random.default_rng(SEEDS[0] + 200000).permutation(n))
        immutable_npz(clean_dir / 'truth.npz', clean_actions=clean['actions'], is_rare=rec,
            is_dense=dense, is_corrupt=zeros, support=support)
        datasets.append(dict(task=task, source=str(source),
            n=n, trajectories=int(np.sum(boundaries[:n])), qlearning_n=int(np.sum(clean['timeouts'] < .5))))
        for algorithm in ['rdt_repair_on','riql']:
            jobs.append(dict(run_id=f'{task}_{algorithm}_clean_s{SEEDS[0]}', task=task,
                algorithm=algorithm, arm='clean', seed=SEEDS[0], data_id=task+'_clean', panel='clean_sanity'))
        for seed in SEEDS:
            condition=dict(task=task,channel='action',rate=.12,strength=1.,seed=seed,panel='complete_algorithms')
            pair=stress.simulated_pair(clean,support,condition)
            for arm,bundle in pair.items():
                data_id=f'{task}_{arm}_s{seed}'
                folder=a.out/'data'/data_id
                folder.mkdir(parents=True,exist_ok=True)
                observed={k:v.copy() for k,v in clean.items()}
                observed['actions']=bundle['observed']['actions']
                rec,dec,rare,dense=stress.evaluator_cohorts(support,bundle['corrupt'],
                    np.random.default_rng(seed+200000).permutation(n))
                immutable_npz(folder/'observed.npz',**observed)
                immutable_npz(folder/'truth.npz',clean_actions=clean['actions'],is_rare=rec,
                    is_dense=dense,is_corrupt=bundle['corrupt'],support=support)
                write_json(folder/'metadata.json',dict(condition=condition,arm=arm,n=n,
                    corrupt_n=int(bundle['corrupt'].sum()),realized_corruption=bundle['diagnostics']))
                for algorithm in ['rdt_repair_off','rdt_repair_on','riql']:
                    jobs.append(dict(run_id=f'{task}_{algorithm}_{arm}_s{seed}',task=task,
                        algorithm=algorithm,arm=arm,seed=seed,data_id=data_id,panel='main'))
    assert len(jobs)==40
    # Clean baselines first, then paired repair-off/on and RIQL.
    jobs.sort(key=lambda j:0 if j['panel']=='clean_sanity' else 1)
    freeze(a.out/'jobs.json',jobs)
    freeze(a.out/'datasets.json',datasets)
    print(json.dumps(dict(jobs=len(jobs),datasets=datasets),indent=2))


if __name__=='__main__':
    main()
