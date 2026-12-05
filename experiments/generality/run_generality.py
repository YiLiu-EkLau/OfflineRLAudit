"""Task-family and replay-quality experiments, with a fixed small Maze2D test.

Commands: prepare, run, summarize, self-test. Selection uses development data.
Uses sibling policy utilities but owns all output and queue bookkeeping.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
POLICY = HERE.parent / "policy"
MAZE_RUNNER = HERE / "maze_policy_wrapper.py"
sys.path.insert(0, str(POLICY))
from run_soft_cohorts import candidates, hard_weights, audit, choose, atomic, save_arrays

TASKS = ("maze2d-umaze-v1", "maze2d-umaze-dense-v1", "walker2d-medium-replay-v2")
DEV_SEEDS = (73101, 73102, 73103)
TEST_SEEDS = (74101, 74102, 74103)
VERSION = 2
FIELDS = ("observations", "actions", "rewards", "next_observations", "terminals", "timeouts")


def now():
    return datetime.now(timezone.utc).isoformat()


def sanitize(obj):
    if isinstance(obj, dict): return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray): return sanitize(obj.tolist())
    if isinstance(obj, (float, np.floating)): return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer): return int(obj)
    if isinstance(obj, np.bool_): return bool(obj)
    return obj


def freeze(path, value):
    value = sanitize(value)
    if Path(path).exists():
        if json.loads(Path(path).read_text(encoding="utf-8")) != value:
            raise RuntimeError("Saved experiment configuration changed: " + str(path))
    else:
        atomic(path, value)


def load_source(path):
    import h5py
    if path.suffix in (".hdf5", ".h5"):
        with h5py.File(path, "r") as h:
            raw = {k: np.asarray(h[k]) for k in FIELDS if k in h}
    else:
        with np.load(path, allow_pickle=False) as h:
            raw = {k: h[k] for k in FIELDS if k in h}
    required = {"observations", "actions", "rewards", "terminals", "timeouts"}
    if not required.issubset(raw):
        raise ValueError("Need explicit source fields: " + str(required - set(raw)))
    n = len(raw["observations"])
    for key, value in raw.items():
        if len(value) != n or not np.isfinite(value).all():
            raise ValueError("Invalid source field " + key)
    for key in ["rewards", "terminals", "timeouts"]:
        raw[key] = raw[key].reshape(n)
    return raw


def temporal_split(raw, target=100000, guard=1000):
    """Two separated chronological blocks with original successor states.

    Source timeout transitions are dropped, matching D4RL's default Q-learning
    conversion. Timeouts are not terminal labels. True terminal transitions
    without explicit successors get self-loop successors (bootstrap is zero).
    Last source row is omitted only when no explicit successor is available.
    """
    n = len(raw["rewards"])
    valid = np.ones(n, dtype=bool)
    valid[raw["timeouts"] > .5] = False
    if "next_observations" not in raw: valid[-1] = False
    ix = np.flatnonzero(valid)
    if len(ix) < 2 * target or ix[-target] - ix[target - 1] < guard:
        raise ValueError(f"Need two {target}-row chronological blocks with {guard}-row source gap; source has {n} rows")
    groups = {"development": ix[:target], "test": ix[-target:]}
    data = {}
    for stage, selected in groups.items():
        part = {key: np.asarray(raw[key][selected]).copy() for key in FIELDS if key in raw}
        if "next_observations" not in part:
            successor = selected + 1
            terminal = raw["terminals"][selected] > .5
            successor[terminal] = selected[terminal]
            part["next_observations"] = raw["observations"][successor].copy()
        # Segmentation metadata follows actual gaps; it is not a done signal.
        part["timeouts"] = np.r_[np.diff(selected) != 1, True].astype(np.float32)
        part["terminals"] = raw["terminals"][selected].astype(np.float32)
        data[stage] = {key: np.asarray(part[key], dtype=np.float32) for key in FIELDS}
    if np.intersect1d(groups["development"], groups["test"]).size:
        raise AssertionError("Source transition leakage")
    meta = {"source_n": n, "per_split_n": target, "source_timeout_rows": int(np.count_nonzero(raw["timeouts"])),
            "source_terminal_rows": int(np.count_nonzero(raw["terminals"])),
            "dropped_source_timeouts": int(np.count_nonzero(raw["timeouts"])),
            "source_gap": int(groups["test"][0] - groups["development"][-1] - 1),
            "development_source_range": [int(groups["development"][0]), int(groups["development"][-1])],
            "test_source_range": [int(groups["test"][0]), int(groups["test"][-1])],
            "successor_semantics": "Explicit if provided; otherwise adjacent original source row, excluding timeout edge; terminal self-loop; timeout never converted to terminal",
            "holdout_scope": "Separate chronological blocks from one source log"}
    return data, groups, meta


def heldout_support(development, test, workers):
    from scipy.spatial import cKDTree
    x = np.column_stack([development["observations"], development["actions"]]).astype(np.float32)
    q = np.column_stack([test["observations"], test["actions"]]).astype(np.float32)
    mean, sd = x.mean(0), x.std(0) + 1e-6
    x, q = (x - mean) / sd, (q - mean) / sd
    if x.shape[1] > 8:
        matrix = np.random.default_rng(0).normal(size=(x.shape[1], 8)).astype(np.float32)
        matrix, _ = np.linalg.qr(matrix)
        x, q = (x @ matrix).astype(np.float32), (q @ matrix).astype(np.float32)
    tree = cKDTree(x)
    dd, _ = tree.query(x, k=[22], workers=workers)
    td, _ = tree.query(q, k=[21], workers=workers)
    dd, td = np.log1p(dd[:, 0]), np.log1p(td[:, 0])
    # Fixed development distance map, with the same robust-scaling recipe.
    med = np.median(dd); mad = np.median(np.abs(dd - med)) + 1e-6
    zz = (dd - med) / (1.4826 * mad)
    lo, hi = np.percentile(zz, [1, 99])
    def apply(raw):
        z = (raw - med) / (1.4826 * mad)
        return np.clip((z - lo) / (hi - lo + 1e-6), 0., 1.).astype(np.float32)
    return {"development": apply(dd), "test": apply(td)}


def corrupt_pair(data, support, seed, shift):
    """Paired additive reward perturbations at different locations."""
    n = len(support); count = int(.12 * n); rare_count = int(.08 * n)
    rare_pool = np.flatnonzero(support >= np.quantile(support, .55))
    dense_pool = np.flatnonzero(support <= np.quantile(support, .75))
    rng = np.random.default_rng(seed)
    # Shared REC makes the negative group identical in the paired placement test.
    rare_ix = rng.choice(rare_pool, rare_count, replace=False)
    available = np.ones(n, dtype=bool); available[rare_ix] = False
    # Random allocation is uniform over non-REC rows. Document this conditioning.
    random_ix = np.random.default_rng(seed + 1).choice(np.flatnonzero(available), count, replace=False)
    dense_candidates = dense_pool[available[dense_pool]]
    dense_ix = np.random.default_rng(seed + 2).choice(dense_candidates, count, replace=False)
    signs = np.ones(count, dtype=np.float64); signs[:count // 2] = -1
    np.random.default_rng(seed + 100000).shuffle(signs)
    perturbation = shift * signs
    output = {}
    for arm, chosen in [("random_global", random_ix), ("dense_support", dense_ix)]:
        chosen = np.sort(chosen)
        observed = {key: value.copy() for key, value in data.items()}
        observed["rewards"][chosen] = (data["rewards"][chosen].astype(np.float64) + perturbation).astype(np.float32)
        rare = np.zeros(n, dtype=bool); rare[rare_ix] = True
        dense = np.zeros(n, dtype=bool); dense[dense_pool] = True
        corrupt = np.zeros(n, dtype=bool); corrupt[chosen] = True
        labels = {"is_rare": rare, "is_dense": dense, "is_corrupt": corrupt}
        actual = observed["rewards"][chosen].astype(np.float64) - data["rewards"][chosen].astype(np.float64)
        output[arm] = (observed, labels, actual)
    delta = np.max(np.abs(output["random_global"][2] - output["dense_support"][2]))
    if delta > max(2e-6, abs(shift) * 2e-6):
        raise AssertionError("Perturbation multisets differ beyond float32 rounding")
    return output, {"same_rec": True, "corrupt_n": count, "shift_magnitude": shift,
                    "max_float32_pair_difference": float(delta),
                    "random_placement_domain": "uniform among non-REC rows; matched fixed clean REC in both arms"}


def save_score_pair(args, task, stage, seed, data, support, shift, clean_cal):
    from score_iql_bench.detectors import (crossfit_reward_residual, robust_scale, conditional_z_score,
        fit_conditional_rank_calibrator, apply_conditional_rank_calibrator, detector_report)
    directory = args.out / stage / task / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    finish = directory / "diagnostics.json"
    if finish.exists():
        old = json.loads(finish.read_text())
        expected = {"task": task, "stage": stage, "seed": seed}
        if any(old.get(key) != value for key, value in expected.items()):
            raise RuntimeError("Cached cell configuration changed: " + str(directory))
        for rel in old["files"]:
            if not (directory / rel).is_file(): raise FileNotFoundError(directory / rel)
        return old
    prepared, check = corrupt_pair(data, support, seed, shift)
    features = np.column_stack([data["observations"], data["actions"]])
    residuals = {}
    for arm, (observed, labels, _) in prepared.items():
        target = directory / arm; target.mkdir(exist_ok=True)
        partial = target / "base_scores.npz"
        if partial.exists():
            with np.load(partial) as z: residuals[arm] = z["residual"]
        else:
            residuals[arm] = crossfit_reward_residual(features, observed["rewards"], folds=3, epochs=args.epochs,
                                                     seed=0, device=args.device)
            save_arrays(partial, residual=residuals[arm])
        save_arrays(target / "training_data.npz", **observed)
        save_arrays(target / "labels.npz", **labels)
    shared_cal = fit_conditional_rank_calibrator(np.concatenate(list(residuals.values())),
                                                np.concatenate([support, support]), bins=10)
    reports, selection_metrics, files = {}, {}, []
    for arm, (observed, labels, _) in prepared.items():
        residual = residuals[arm]
        raw = robust_scale(residual)
        cond = conditional_z_score(residual, support, bins=10)
        scores = {"raw": raw, "armwise_conditional": cond,
                  "shared_conditional": apply_conditional_rank_calibrator(residual, support, shared_cal),
                  "clean_frozen_conditional": apply_conditional_rank_calibrator(residual, support, clean_cal)}
        candidates_here = candidates(raw, cond, support)
        reports[arm] = detector_report(scores, labels["is_rare"], labels["is_corrupt"], labels["is_dense"],
            support_score=support, support_match_mode="caliper", support_match_caliper=.0025)
        selection_metrics[arm] = {"metrics": {name: audit(hard_weights(score), labels, score) for name, score in candidates_here.items()}}
        target = directory / arm
        save_arrays(target / "scores.npz", support=support, residual=residual, **scores, **candidates_here)
        for file in ["training_data.npz", "labels.npz", "scores.npz", "base_scores.npz"]:
            files.append(arm + "/" + file)
    value = {"task": task, "stage": stage, "seed": seed, "paired_perturbations": check,
             "reports": sanitize(reports), "selection_metrics": selection_metrics, "files": files}
    atomic(finish, value)
    print(json.dumps({"event": "diagnostic_pair_complete", "task": task, "stage": stage, "seed": seed}), flush=True)
    return value


def prepare(args):
    sys.path.insert(0, str(args.code_root))
    import torch
    from score_iql_bench.detectors import crossfit_reward_residual, fit_conditional_rank_calibrator
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    if (args.sample_n != 100000 or args.epochs != 10) and not args.smoke:
        raise ValueError("Nonstandard sample size or epochs require --smoke")
    sources = {task: args.data_dir / (task + ".hdf5") for task in args.tasks}
    for task, path in sources.items():
        if not path.exists(): raise FileNotFoundError(path)
    args.out.mkdir(parents=True, exist_ok=True)
    proto = {"version": VERSION, "tasks": args.tasks, "datasets": {k: str(v) for k, v in sources.items()},
             "source_task_ids": list(sources), "sample_n": args.sample_n, "epochs": args.epochs,
             "source_provider": "Public D4RL datasets",
             "device": args.device, "threads": args.threads, "smoke": args.smoke,
             "dev_seeds": list(DEV_SEEDS), "test_seeds": list(TEST_SEEDS),
             "split": "first and last 100k valid chronological rows, >=1000 source-row guard",
             "timeout": "source timeout rows dropped; timeouts never treated as true terminals; original successors only",
             "support": "clean development-only standardization/8D QR/tree; development21st nonself, test21st independent neighbor; frozen development robust-scale map",
             "corruption": {"fraction": .12, "rare_fraction": .08, "rare_q": .55, "dense_q": .75,
                 "maze_shift": "balanced +/-1 additive reward logging error in both sparse and dense settings; no clipping",
                 "replay_shift": "+/-0.1*development clean reward SD, frozen for test",
                 "paired": "same perturbation values, shared REC; random placement uniform on non-REC rows"},
             "calibration": {"armwise": "each observed arm", "shared": "pooled paired observed arms",
                             "clean_frozen": "development clean response and support only"},
             "candidates": "21 candidates: raw/conditional/mix_half minus lambda support percentile, lambda0,.125,.25,.5,1,2,4",
             "selection": "development dense arm only; max mean AUC vs max mean DEC recall with meanREC FIR<=.10; deterministic fallback minFIR/maxrecall",
             "policy": {"env": "maze2d-umaze-v1", "paired_seeds": list(TEST_SEEDS), "policy_seed_offset": 200000,
                 "steps": 1000000, "eval_interval": 50000, "episodes": 10, "tail": [800000, 850000, 900000, 950000, 1000000],
                 "roles": ["clean_none", "corrupt_none", "conditional", "auc_selected", "audit_selected"],
                 "weights": "exact12% deletion masks, generated without test labels; identical masks deduplicated",
                 "reward_scaling": "disabled; original sparse reward units retained", "learner": "unchanged IQL; CPU one thread per run",
                 "no_learning_baselines": ["zero_action", "uniform_random_action"],
                 "selection_stage": "development", "comparison": "three paired test seeds"},
             "generality_scope": {"maze2d": "Maze2D sparse/dense reward pair",
                                  "walker2d-medium-replay": "locomotion with medium-replay data"}}
    freeze(args.out / "protocol.json", proto)
    datasets, supports, shifts, calibrators = {}, {}, {}, {}
    for task, source in sources.items():
        raw = load_source(source)
        data, indices, meta = temporal_split(raw, args.sample_n, guard=1000 if not args.smoke else 10)
        if task.startswith("maze2d") and np.any(raw["terminals"]):
            raise ValueError("Expected continuing Maze2D source without true terminal labels; investigate source version")
        sup = heldout_support(data["development"], data["test"], args.threads)
        datasets[task], supports[task] = data, sup
        shifts[task] = 1.0 if task.startswith("maze2d") else float(.1 * data["development"]["rewards"].std())
        if shifts[task] <= 0: raise ValueError("Zero replay reward scale")
        directory = args.out / "data" / task
        for stage in ["development", "test"]:
            save_arrays(directory / (stage + ".npz"), **data[stage])
            save_arrays(directory / (stage + "_support.npz"), support=sup[stage], source_indices=indices[stage])
        atomic(directory / "split.json", meta)
        atomic(directory / "support_diagnostics.json", {stage: {"min": float(u.min()), "max": float(u.max()),
            "unique": int(len(np.unique(u))), "fraction_clipped_zero": float(np.mean(u == 0)),
            "fraction_clipped_one": float(np.mean(u == 1)), "q55": float(np.quantile(u, .55)),
            "q75": float(np.quantile(u, .75))} for stage, u in sup.items()})
        dev = data["development"]
        cache = directory / "clean_calibration.npz"
        if cache.exists():
            with np.load(cache) as z: residual = z["residual"]
        else:
            residual = crossfit_reward_residual(np.column_stack([dev["observations"], dev["actions"]]), dev["rewards"],
                                               folds=3, epochs=args.epochs, seed=0, device=args.device)
            save_arrays(cache, residual=residual)
        calibrators[task] = fit_conditional_rank_calibrator(residual, sup["development"], bins=10)
    # Select candidates on the development split, then evaluate the test split.
    maze = "maze2d-umaze-v1"
    choice = None
    if maze in datasets:
        development = []
        for seed in DEV_SEEDS:
            row = save_score_pair(args, maze, "development", seed, datasets[maze]["development"],
                                 supports[maze]["development"], shifts[maze], calibrators[maze])
            development.append(row["selection_metrics"]["dense_support"])
        choice = choose(development)
    freeze(args.out / "selection.json", {"choice": choice, "selection_stage": "development"})
    for task in args.tasks:
        for seed in TEST_SEEDS:
            save_score_pair(args, task, "test", seed, datasets[task]["test"], supports[task]["test"], shifts[task], calibrators[task])
    runs, logical = [], []
    if choice is not None:
        for seed in TEST_SEEDS:
            directory = args.out / "test" / maze / str(seed) / "dense_support"
            with np.load(directory / "scores.npz") as z:
                # Apply the candidates selected on development data to test scores.
                weights = {name: hard_weights(z[name]) for name in set(choice["roles"].values())}
            weights["none"] = np.ones(args.sample_n, np.float32)
            save_arrays(directory / "weights.npz", **weights)
            roles = {**choice["roles"], "corrupt_none": "none"}
            with np.load(directory / "labels.npz") as z: labels = {k: z[k] for k in ["is_rare", "is_dense", "is_corrupt"]}
            atomic(directory / "actual_intervention.json", {"roles": roles,
                   "metrics": {name: audit(weights[name], labels) for name in weights}, "weight_source": "test scores for development-selected candidates"})
            grouped = []
            for role, name in roles.items():
                for items in grouped:
                    if np.array_equal(weights[name], weights[items[0][1]]):
                        items.append((role, name))
                        break
                else:
                    grouped.append([(role, name)])
            for items in grouped:
                key = items[0][1]; rid = f"maze_c{seed}_dense_{key}"
                run = {"run_id": rid, "seed": seed, "policy_seed": seed + 200000, "env": maze,
                       "dataset": str(directory / "training_data.npz"), "labels": str(directory / "labels.npz"),
                       "weights": str(directory / "weights.npz"), "weight_key": key}
                runs.append(run)
                logical.extend({"run_id": rid, "seed": seed, "role": role} for role, _ in items)
            clean_dir = args.out / "test" / maze / str(seed) / "clean"
            sup = supports[maze]["test"]
            save_arrays(clean_dir / "labels.npz", is_rare=sup >= np.quantile(sup, .55),
                        is_dense=sup <= np.quantile(sup, .75), is_corrupt=np.zeros(len(sup), bool))
            save_arrays(clean_dir / "weights.npz", none=np.ones(len(sup), np.float32))
            rid = f"maze_c{seed}_clean_none"
            run = {"run_id": rid, "seed": seed, "policy_seed": seed + 200000, "env": maze,
                   "dataset": str(args.out / "data" / maze / "test.npz"), "labels": str(clean_dir / "labels.npz"),
                   "weights": str(clean_dir / "weights.npz"), "weight_key": "none"}
            runs.append(run); logical.append({"run_id": rid, "seed": seed, "role": "clean_none"})
    freeze(args.out / "policy_jobs.json", {"protocol": proto, "selection": choice,
        "runs": runs, "logical_runs": logical, "physical_runs": len(runs), "logical_count": len(logical), "smoke": args.smoke})
    summarize(args.out)


def no_learning(prepared):
    import gym
    import d4rl  # noqa: F401
    import d4rl.pointmaze  # noqa: F401
    target = prepared / "no_learning_baselines.json"
    if target.exists(): return
    rows = []
    for seed in TEST_SEEDS:
        for method in ["zero_action", "uniform_random_action"]:
            env = gym.make("maze2d-umaze-v1")
            episode_returns = []
            for ep in range(10):
                ep_seed = seed + 210000 + ep
                env.seed(ep_seed); state = env.reset()
                rng = np.random.default_rng(ep_seed)
                total, done, step = 0., False, 0
                while not done:
                    action = np.zeros(env.action_space.shape, dtype=np.float32) if method == "zero_action" else rng.uniform(env.action_space.low, env.action_space.high).astype(np.float32)
                    state, reward, done, _ = env.step(action)
                    total += float(reward); step += 1
                    if step > 10000: raise RuntimeError("Maze TimeLimit did not terminate evaluation")
                episode_returns.append(total)
            mean = float(np.mean(episode_returns))
            rows.append({"seed": seed, "method": method, "returns": episode_returns, "mean_return": mean,
                         "mean_normalized_score": float(env.get_normalized_score(mean) * 100)})
            env.close()
    atomic(target, {"rows": rows, "evaluation_seeds": "same policy_seed+10000+episode as trained policies", "learning": False})


def check_policy_result(payload, run, proto):
    cfg = payload.get("config", {}); window = payload.get("fixed_window", {})
    expected = {"steps": 1000000, "seed": run["policy_seed"], "legacy_env": "maze2d-umaze-v1",
                "device": "cpu", "torch_threads": 1, "eval_interval": 50000, "eval_episodes": 10,
                "tail_start": 800000,
                "method": run["weight_key"], "normalize_locomotion_rewards": False, "fixed_reward_scale": None,
                "benchmark_only": False, "dataset": run["dataset"], "labels": run["labels"],
                "weights": run["weights"], "dataset_size": proto["sample_n"], "batch_size": 256}
    reasons = [k for k, v in expected.items() if cfg.get(k) != v]
    if payload.get("status") != "complete": reasons.append("status")
    benchmark_only = window.get("benchmark_only", window.get("eligible_for_paper") is not True)
    if benchmark_only is not False: reasons.append("benchmark_only")
    if window.get("evaluated_steps") != [800000, 850000, 900000, 950000, 1000000]: reasons.append("tail")
    evaluations = payload.get("result", {}).get("evaluations", [])
    if [r.get("step") for r in evaluations] != list(range(50000, 1000001, 50000)): reasons.append("evaluation_grid")
    tail = [r["normalized_score"] for r in evaluations if r["step"] >= 800000]
    if not tail or not np.isclose(np.mean(tail), window.get("mean_normalized_score", np.nan), rtol=0, atol=1e-10): reasons.append("endpoint")
    return reasons


def run_queue(args):
    import fcntl
    p = args.prepared.resolve()
    jobs = json.loads((p / "policy_jobs.json").read_text())
    proto = json.loads((p / "protocol.json").read_text())
    if jobs["smoke"]: raise ValueError("Smoke prepared data cannot enter the formal policy queue")
    selection = json.loads((p / "selection.json").read_text())["choice"]
    if jobs["protocol"] != proto or jobs["selection"] != selection:
        raise RuntimeError("Saved experiment configuration changed")
    if not 1 <= args.workers <= 6: raise ValueError("Use1..6 CPU workers")
    lock = (p / "queue.lock").open("a+"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for run in jobs["runs"]:
        for key in ["dataset", "labels", "weights"]:
            if not Path(run[key]).is_file(): raise FileNotFoundError(run[key])
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               D4RL_SUPPRESS_IMPORT_ERROR="1", PYTHONUNBUFFERED="1")
    # The lightweight no-learning evaluation runs in this process; configure
    # the same MuJoCo runtime before importing Gym/D4RL there.
    for key in ["MUJOCO_PY_MUJOCO_PATH", "MUJOCO_PY_FORCE_CPU", "MUJOCO_GL", "LD_LIBRARY_PATH", "D4RL_SUPPRESS_IMPORT_ERROR"]:
        if key in env:
            os.environ[key] = env[key]
    no_learning(p)
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < args.workers: raise RuntimeError("Insufficient CPU affinity")
    slots = list(range(args.workers)); pending = list(jobs["runs"]); active = {}; done = []; failed = []
    (p / "logs").mkdir(exist_ok=True)
    def snapshot():
        running = []
        for pid, item in active.items():
            progress = p / "checkpoints" / item["run"]["run_id"] / (item["run"]["weight_key"] + ".progress.json")
            row = json.loads(progress.read_text()) if progress.exists() else None
            running.append({"pid": pid, "run_id": item["run"]["run_id"], "progress": row})
        atomic(p / "queue_status.json", {"at_utc": now(), "total": len(jobs["runs"]), "pending": len(pending),
                   "running": running, "completed": done, "failed": failed})
    while pending or active:
        while pending and slots:
            run = pending.pop(0); rid = run["run_id"]
            result = p / "policy_runs" / (rid + "." + run["weight_key"] + ".json")
            if result.exists():
                why = check_policy_result(json.loads(result.read_text()), run, proto)
                if why: raise RuntimeError("Invalid completed run: " + rid + " " + str(why))
                done.append(rid); continue
            command = [sys.executable, str(MAZE_RUNNER), "--dataset", run["dataset"],
                "--labels", run["labels"], "--weights", run["weights"], "--method", run["weight_key"],
                "--env", run["env"], "--out", str(p / "policy_runs" / (rid + ".json")), "--code-root", str(args.code_root),
                "--seed", str(run["policy_seed"]), "--steps", "1000000", "--eval-interval", "50000", "--eval-episodes", "10",
                "--tail-start", "800000", "--checkpoint-dir", str(p / "checkpoints" / rid), "--checkpoint-interval", "50000",
                "--device", "cpu", "--torch-threads", "1", "--no-normalize-locomotion-rewards", "--resume"]
            slot = slots.pop(0); log = (p / "logs" / (rid + ".log")).open("a")
            proc = subprocess.Popen(command, cwd=args.code_root, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            os.sched_setaffinity(proc.pid, {cpus[slot]})
            active[proc.pid] = {"proc": proc, "run": run, "slot": slot, "log": log, "result": result}
            print("POLICY_START", rid, proc.pid, flush=True)
        for pid, item in list(active.items()):
            code = item["proc"].poll()
            if code is None: continue
            item["log"].close()
            why = ["exit_" + str(code)] if code else []
            if not item["result"].exists(): why.append("missing_result")
            else: why.extend(check_policy_result(json.loads(item["result"].read_text()), item["run"], proto))
            if why: failed.append({"run_id": item["run"]["run_id"], "reasons": why})
            else: done.append(item["run"]["run_id"])
            slots.append(item["slot"]); del active[pid]
        snapshot()
        if pending or active: time.sleep(5)
    summarize(p)
    atomic(p / "QUEUE_DONE.json", {"at_utc": now(), "completed": len(done), "expected": len(jobs["runs"]), "failed": failed})
    if failed: raise SystemExit(1)


def statistics(values):
    from scipy.stats import t
    x = np.asarray(values, dtype=float)
    if not len(x): return None
    mean = float(x.mean()); sd = float(x.std(ddof=1)) if len(x) > 1 else None
    half = float(t.ppf(.975, len(x) - 1) * sd / np.sqrt(len(x))) if len(x) > 1 else None
    signs = np.array(list(itertools.product([-1, 1], repeat=len(x))))
    return {"n": len(x), "mean": mean, "sd": sd, "ci95": [mean - half, mean + half] if half is not None else None,
            "exact_signflip_p": float(np.mean(np.abs(signs @ x / len(x)) >= abs(mean) - 1e-12)), "values": x.tolist()}


def summarize(out):
    out = Path(out); proto = json.loads((out / "protocol.json").read_text())
    reports = [json.loads(p.read_text()) for p in sorted((out / "test").glob("*/*/diagnostics.json"))]
    per_seed, diffs = [], []
    for r in reports:
        for method in ["raw", "armwise_conditional", "shared_conditional", "clean_frozen_conditional"]:
            rows = {}
            for arm in ["random_global", "dense_support"]:
                value = r["reports"][arm][method]
                op = value["operating_audit"]
                rows[arm] = {"auc": value["corruption_auc"],
                             "recall_fir10": op["fixed_rare_clean_fir"]["0.10"]["dense_corrupt_recall"],
                             "recall_budget12": op["budget_frontier"]["0.12"]["dense_corrupt_recall"],
                             "fir_budget12": op["budget_frontier"]["0.12"]["rare_clean_fir"],
                             "mcc": value.get("matched_support_paired_concordance")}
                per_seed.append({"task": r["task"], "seed": r["seed"], "method": method, "arm": arm, **rows[arm]})
            diffs.append({"task": r["task"], "seed": r["seed"], "method": method,
                **{key: rows["dense_support"][key] - rows["random_global"][key] if rows["dense_support"][key] is not None and rows["random_global"][key] is not None else None for key in rows["dense_support"]}})
    summaries = []
    for task, method in sorted(set((x["task"], x["method"]) for x in diffs)):
        group = [r for r in diffs if r["task"] == task and r["method"] == method]
        summaries.append({"task": task, "method": method, "planned_pairs": 3,
            **{key: statistics([r[key] for r in group if r[key] is not None]) for key in ["auc", "recall_fir10", "recall_budget12", "fir_budget12", "mcc"]}})
    result = {"diagnostic_pairs_completed": len(reports), "diagnostic_pairs_expected": len(proto["tasks"]) * 3,
              "per_seed": per_seed, "dense_minus_random": summaries, "smoke": proto["smoke"],
              "scope": "Per-comparison 95% t intervals across paired corruption seeds on fixed chronological test blocks"}
    jobs_path = out / "policy_jobs.json"
    if jobs_path.exists():
        jobs = json.loads(jobs_path.read_text()); values = {}; invalid = []; missing = []
        for run in jobs["runs"]:
            p = out / "policy_runs" / (run["run_id"] + "." + run["weight_key"] + ".json")
            if not p.exists(): missing.append(run["run_id"]); continue
            payload = json.loads(p.read_text()); why = check_policy_result(payload, run, proto)
            if why: invalid.append({"run_id": run["run_id"], "reasons": why}); continue
            values[run["run_id"]] = payload["fixed_window"]["mean_normalized_score"]
        logical = [{**r, "score": values[r["run_id"]]} for r in jobs["logical_runs"] if r["run_id"] in values]
        lookup = {(r["seed"], r["role"]): r["score"] for r in logical}
        comparisons = []
        for a, b in [("audit_selected", "auc_selected"), ("audit_selected", "conditional"),
                     ("audit_selected", "corrupt_none"), ("corrupt_none", "clean_none")]:
            paired = [lookup[(s, a)] - lookup[(s, b)] for s in TEST_SEEDS if (s, a) in lookup and (s, b) in lookup]
            comparisons.append({"name": a + "_minus_" + b, "planned_pairs": 3, "statistics": statistics(paired)})
        result["policy"] = {"completed": len(values), "expected": len(jobs["runs"]), "missing": missing,
                            "invalid": invalid, "logical": logical, "comparisons": comparisons,
                            "complete": not missing and not invalid}
    atomic(out / "summary.json", sanitize(result))
    return result


def self_test():
    import ast
    wrapper_ast = ast.parse(MAZE_RUNNER.read_text(encoding="utf-8"))
    imports = {alias.name for node in ast.walk(wrapper_ast) if isinstance(node, ast.Import) for alias in node.names}
    assert "d4rl.pointmaze" in imports, "Maze policy runner must register pointmaze explicitly"
    this_ast = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    baseline = next(node for node in this_ast.body if isinstance(node, ast.FunctionDef) and node.name == "no_learning")
    baseline_imports = {alias.name for node in ast.walk(baseline) if isinstance(node, ast.Import) for alias in node.names}
    assert "d4rl.pointmaze" in baseline_imports, "No-learning baselines must register pointmaze explicitly"
    n = 10000
    obs = np.column_stack([np.arange(n), np.arange(n) + 1]).astype(np.float32)
    raw = {"observations": obs, "actions": np.zeros((n, 1), np.float32), "rewards": np.arange(n) % 2,
           "terminals": np.zeros(n), "timeouts": np.zeros(n)}
    raw["timeouts"][99::100] = 1
    data, indices, meta = temporal_split(raw, target=1000, guard=100)
    assert not np.intersect1d(indices["development"], indices["test"]).size
    for stage in data:
        assert not data[stage]["terminals"].any()
        assert np.array_equal(data[stage]["next_observations"][:, 0], indices[stage] + 1)
        assert not (raw["timeouts"][indices[stage]] > .5).any()
    support = np.linspace(0, 1, 1000)
    pairs, check = corrupt_pair(data["test"], support, 123, 1.)
    a, b = pairs["random_global"], pairs["dense_support"]
    assert np.array_equal(a[1]["is_rare"], b[1]["is_rare"])
    assert np.array_equal(np.sort(a[2]), np.sort(b[2]))
    assert not (a[1]["is_rare"] & a[1]["is_corrupt"]).any()
    assert a[1]["is_corrupt"].sum() == b[1]["is_corrupt"].sum() == 120
    score = np.linspace(0, 1, 1000)
    w = hard_weights(score)
    assert (w == 0).sum() == 120
    assert np.array_equal(w, hard_weights(score))
    # Changing evaluation labels cannot change observable score masks.
    modified = {key: ~value for key, value in a[1].items()}
    assert not np.array_equal(audit(w, a[1])["rec_fir"], audit(w, modified)["rec_fir"])
    assert np.array_equal(w, hard_weights(score))
    print(json.dumps({"self_test": "PASS", "checks": ["explicit Maze registration in policy and no-learning runners", "chronological source separation", "true successor indexing", "timeout not terminal", "paired additive values", "identical clean REC", "exact12% label-free mask"]}), flush=True)


def main():
    p = argparse.ArgumentParser(); subs = p.add_subparsers(dest="command", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("--data-dir", type=Path, default=Path("data_full")); prep.add_argument("--code-root", type=Path, default=HERE.parents[1])
    prep.add_argument("--out", type=Path, required=True); prep.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    prep.add_argument("--device", choices=["cpu", "cuda"], default="cuda"); prep.add_argument("--threads", type=int, default=4)
    prep.add_argument("--sample-n", type=int, default=100000); prep.add_argument("--epochs", type=int, default=10)
    prep.add_argument("--smoke", action="store_true")
    run = subs.add_parser("run"); run.add_argument("--prepared", type=Path, required=True)
    run.add_argument("--code-root", type=Path, default=HERE.parents[1]); run.add_argument("--workers", type=int, default=3)
    summary = subs.add_parser("summarize"); summary.add_argument("--prepared", type=Path, required=True)
    subs.add_parser("self-test")
    args = p.parse_args()
    if args.command == "prepare": prepare(args)
    elif args.command == "run": run_queue(args)
    elif args.command == "summarize": summarize(args.prepared)
    else: self_test()


if __name__ == "__main__":
    main()
