"""Reproducible adapters around unmodified official RDT/RIQL definitions."""
import ast
import copy
import importlib.util
import json
import math
from pathlib import Path
import random
import types
import __future__
import numpy as np

TASKS = ['hopper', 'walker2d']
SEEDS = [20261201, 20261202, 20261203]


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


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(native(obj), indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def freeze(path, obj):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != native(obj):
            raise RuntimeError('Saved configuration changed: ' + str(path))
    else:
        write_json(path, obj)


def npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(path)


def extract(path, names, namespace):
    source = Path(path).read_text(encoding='utf-8-sig')
    tree = ast.parse(source, filename=str(path))
    defs = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    if {node.name for node in defs} != set(names):
        raise RuntimeError('Missing official definitions: ' + str(path))
    # Bodies and decorators remain unchanged. Postponed annotations remove
    # annotation-only dependencies on logging/gym modules.
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(path), 'exec',
                 flags=__future__.annotations.compiler_flag), namespace)


def _official_namespace(official_root):
    import torch
    from torch import nn
    from torch.nn import functional as F
    root = Path(official_root)
    spec = importlib.util.spec_from_file_location('official_networks', root / 'utils/networks.py')
    networks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(networks)
    ns = dict(np=np, torch=torch, nn=nn, F=F, copy=copy, math=math,
              MLP=networks.MLP, MLPBlock=networks.MLPBlock,
              ResidualBlock=networks.ResidualBlock, TransformerBlock=networks.TransformerBlock,
              CosineAnnealingLR=torch.optim.lr_scheduler.CosineAnnealingLR,
              EXP_ADV_MAX=100., LOG_STD_MIN=-5., LOG_STD_MAX=2.)
    return ns


def load_decision_transformer(official_root):
    ns = _official_namespace(official_root)
    extract(Path(official_root) / 'utils/dt_functions.py', ['DecisionTransformer'], ns)
    return ns['DecisionTransformer']


def load_official(official_root):
    root = Path(official_root)
    ns = _official_namespace(root)
    extract(root / 'utils/dt_functions.py', ['pad_along_axis', 'discounted_cumsum',
            'SequenceDataset', 'DecisionTransformer'], ns)
    dt = types.SimpleNamespace(DecisionTransformer=ns['DecisionTransformer'])
    ns['dt_func'] = dt
    extract(root / 'RDT.py', ['set_model', 'loss_fn', 'correct_outliers', 'compute_loss'], ns)
    extract(root / 'utils/run_mean_std.py', ['RunningMeanStd'], ns)
    extract(root / 'algos/RIQL.py', ['soft_update', 'smooth_l1_loss', 'asymmetric_l2_loss',
            'VectorizedLinear', 'VectorizedQ', 'ValueFunction', 'DeterministicPolicy',
            'ImplicitQLearning'], ns)
    return types.SimpleNamespace(**{k: v for k, v in ns.items() if not k.startswith('__')})


def rng_state():
    import torch
    return dict(numpy=np.random.get_state(), python=random.getstate(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    import torch
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'].cpu())
    if torch.cuda.is_available() and state['cuda']:
        torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda']])


def seed_all(seed):
    import torch
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(path, payload):
    import torch
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def build_sequences(api, observed, labels, config):
    # Reuse the official sampling/window/repair methods, adapting only input I/O.
    obj = api.SequenceDataset.__new__(api.SequenceDataset)
    boundaries = observed['terminals'].astype(bool) | observed['timeouts'].astype(bool)
    if not boundaries[-1]:
        raise ValueError('Prepared sequence batch must end at a real boundary')
    obj.dataset = []
    starts = []
    start = 0
    for end in np.flatnonzero(boundaries):
        stop = int(end) + 1
        if stop - start > config.episode_len:
            raise ValueError('Trajectory exceeds timestep embedding range')
        data = {k: observed[k][start:stop].copy() for k in ['observations', 'actions', 'rewards']}
        # Training tokens receive neutral -1 labels; evaluation uses the saved groups.
        data['attack_mask'] = np.full(stop - start, -1., np.float32)
        data['returns'] = api.discounted_cumsum(data['rewards'], 1.)
        obj.dataset.append(data)
        starts.append(start)
        start = stop
    obj.seq_len = config.seq_len
    obj.max_ep_len = config.episode_len
    obj.reward_scale = config.reward_scale
    obj.recalculate_return = config.recalculate_return
    obj.state_dim = config.state_dim
    obj.action_dim = config.action_dim
    obj.action_range = config.action_range
    obj.state_mean = observed['observations'].mean(0, keepdims=True)
    obj.state_std = observed['observations'].std(0, keepdims=True) + 1e-6
    lens = np.array([len(d['rewards']) for d in obj.dataset])
    obj.sample_prob = lens / lens.sum()
    obj.float_dtype = np.float32
    obj.global_starts = np.asarray(starts)
    obj.lengths = lens
    return obj


def evaluator_metrics(phi, labels):
    rec = labels['is_rare'].astype(bool)
    dec = labels['is_dense'].astype(bool) & labels['is_corrupt'].astype(bool)
    return dict(mean_intervention=float(np.mean(phi)), REC_mean_intervention=float(np.mean(phi[rec])) if rec.any() else None,
                DEC_mean_intervention=float(np.mean(phi[dec])) if dec.any() else None, REC_n=int(rec.sum()), DEC_n=int(dec.sum()))


def evaluate_riql(env, actor, mean, std, episodes, seed, device):
    import torch
    saved = rng_state()
    actor.eval()
    returns = []
    with torch.no_grad():
        for episode in range(episodes):
            env.seed(seed + episode)
            obs = env.reset()
            total = 0.
            for _ in range(1000):
                x = torch.as_tensor((np.asarray(obs)[None] - mean) / std, device=device, dtype=torch.float32)
                action = actor(x).cpu().numpy()[0]
                obs, reward, done, _ = env.step(np.clip(action, env.action_space.low, env.action_space.high))
                total += float(reward)
                if done:
                    break
            returns.append(total)
    actor.train()
    restore_rng(saved)
    return dict(returns=returns, mean_return=float(np.mean(returns)),
                normalized_score=float(env.get_normalized_score(np.mean(returns)) * 100))


def evaluate_rdt(env, model, dataset, target_return, episodes, seed, device):
    import torch
    saved = rng_state()
    model.eval()
    returns_out = []
    with torch.no_grad():
        for episode in range(episodes):
            env.seed(seed + episode)
            obs = env.reset()
            states = torch.zeros(1, 1001, model.state_dim, device=device)
            actions = torch.zeros(1, 1000, model.action_dim, device=device)
            returns = torch.zeros(1, 1001, 1, device=device)
            times = torch.arange(1000, device=device).view(1, -1)
            states[:, 0] = torch.as_tensor((obs - dataset.state_mean) / dataset.state_std, device=device)
            returns[:, 0] = target_return * dataset.reward_scale
            total = 0.
            for step in range(1000):
                lo = max(0, step + 1 - model.seq_len)
                pred, _ = model(states[:, lo:step + 1], actions[:, lo:step + 1],
                                returns[:, lo:step + 1], times[:, lo:step + 1])
                action = pred[0, -1].cpu().numpy()
                action = np.clip(action, env.action_space.low + 1e-6, env.action_space.high - 1e-6)
                obs, reward, done, _ = env.step(action)
                actions[:, step] = torch.as_tensor(action, device=device)
                states[:, step + 1] = torch.as_tensor((obs - dataset.state_mean) / dataset.state_std, device=device)
                returns[:, step + 1] = returns[:, step] - float(reward) * dataset.reward_scale
                total += float(reward)
                if done:
                    break
            returns_out.append(total)
    model.train()
    restore_rng(saved)
    return dict(returns=returns_out, mean_return=float(np.mean(returns_out)),
                normalized_score=float(env.get_normalized_score(np.mean(returns_out)) * 100),
                target_return=target_return)
