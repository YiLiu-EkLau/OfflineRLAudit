"""Run fixed, externally constructed weights through the unchanged local IQL.

Labels provide diagnostic groups. Each method gets an independent legacy
Gym/D4RL-v2 environment. The evaluator resets episode j with
training_seed + 10000 + j at each checkpoint, pairing methods across runs.
Reward normalization uses observed rewards.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import sys
import time
from datetime import datetime, timezone

import numpy as np


RAW_KEYS = ("observations", "actions", "rewards", "next_observations", "terminals", "timeouts")
LABEL_KEYS = ("is_rare", "is_dense", "is_corrupt")
MAZE_ENVS = {"maze2d-umaze-v1", "maze2d-umaze-dense-v1"}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def atomic_checkpoint_save(original_save, checkpoint, value, destination, *args, **kwargs):
    """Atomically replace only this method's checkpoint; forward other saves."""
    if not isinstance(destination, (str, os.PathLike)) or Path(destination).resolve() != Path(checkpoint).resolve():
        return original_save(value, destination, *args, **kwargs)
    target = Path(checkpoint)
    temporary = target.with_name(target.name + ".tmp")
    try:
        result = original_save(value, temporary, *args, **kwargs)
        os.replace(temporary, target)
        return result
    finally:
        if temporary.exists():
            temporary.unlink()


def acquire_run_lock(checkpoint_dir, method):
    """Hold an OS-released, nonblocking exclusive lock for one actual run."""
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Training run locks require the Linux experiment host")
    import fcntl
    lock_path = Path(checkpoint_dir) / f"{method}.lock"
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, OSError) as exc:
        handle.close()
        raise RuntimeError(f"Another process holds this policy run: {lock_path}") from exc
    handle.seek(0)
    handle.truncate()
    json.dump({"pid": os.getpid(), "method": method,
               "locked_at_utc": datetime.now(timezone.utc).isoformat()}, handle)
    handle.flush()
    return handle


def load_observable_dataset(path):
    """Select observable fields before normalization to prevent clean-label leakage."""
    with np.load(path, allow_pickle=False) as data:
        missing = set(RAW_KEYS[:-1]) - set(data.files)
        if missing:
            raise ValueError(f"Missing dataset fields: {sorted(missing)}; explicit next_observations are required")
        raw = {key: np.asarray(data[key]) for key in RAW_KEYS if key in data.files}
        ignored = sorted(set(data.files) - set(raw))
    n = len(raw["observations"])
    if n < 2:
        raise ValueError("Dataset must contain at least two transitions")
    for key, array in raw.items():
        if len(array) != n or not np.isfinite(array).all():
            raise ValueError(f"Invalid dataset shape or nonfinite values in {key}")
    for key in ("rewards", "terminals", "timeouts"):
        if key in raw:
            if raw[key].size != n:
                raise ValueError(f"{key} must have one scalar per transition")
            raw[key] = raw[key].reshape(n)
    if raw["observations"].ndim != 2 or raw["actions"].ndim != 2:
        raise ValueError("Observations and actions must be rank-2 arrays")
    if raw["next_observations"].shape != raw["observations"].shape:
        raise ValueError("next_observations must have the same shape as observations")
    return raw, ignored


def load_labels(path, n):
    with np.load(path, allow_pickle=False) as source:
        labels = {}
        for key in LABEL_KEYS:
            value = np.asarray(source[key])
            if value.shape != (n,) or not np.isin(value, [0, 1]).all():
                raise ValueError(f"{key} must contain exactly {n} binary entries")
            labels[key] = value.astype(bool)
    return labels


def load_weights(path, methods, n):
    output = {}
    with np.load(path, allow_pickle=False) as source:
        for method in methods:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", method):
                raise ValueError(f"Unsafe method identifier: {method!r}")
            if method not in source.files:
                raise ValueError(f"Weight archive has no key {method!r}")
            weight = np.asarray(source[method], dtype=np.float32)
            if weight.shape != (n,) or not np.isfinite(weight).all() or (weight < 0).any() or weight.sum(dtype=np.float64) <= 0:
                raise ValueError(f"Invalid nonnegative weight vector for {method}")
            output[method] = weight
    return output


def weight_audit(weight, labels):
    # Same float32 normalization as train_iql_d4rl, for both actor and critic.
    normalized = weight / (weight.mean() + 1e-6)
    rare, dense, corrupt = (labels[key] for key in LABEL_KEYS)
    masks = {
        "all": np.ones(len(weight), dtype=bool),
        "clean": ~corrupt,
        "corrupt": corrupt,
        "rare_clean": rare & ~corrupt,
        "rare_corrupt": rare & corrupt,
        "dense_clean": dense & ~corrupt,
        "dense_corrupt": dense & corrupt,
    }
    report = {"route": "actor_and_critic_same_weights", "raw_sum": float(weight.sum(dtype=np.float64)),
              "raw_mean": float(weight.mean()), "raw_min": float(weight.min()), "raw_max": float(weight.max()),
              "effective_sample_size": float(weight.sum(dtype=np.float64) ** 2 / np.square(weight.astype(np.float64)).sum())}
    for name, mask in masks.items():
        report[name] = {"count": int(mask.sum()),
                        "normalized_mean": float(normalized[mask].mean()) if mask.any() else None,
                        "mass_share": float(normalized[mask].sum(dtype=np.float64) / normalized.sum(dtype=np.float64)),
                        "fraction_below_0p5": float((normalized[mask] < .5).mean()) if mask.any() else None}
    return report


def fixed_window_summary(evaluations, *, steps, interval, tail_start, benchmark_only):
    expected = list(range(interval, steps + 1, interval))
    target = [step for step in expected if step >= tail_start]
    actual = [int(row["step"]) for row in evaluations]
    if actual != expected:
        raise ValueError(f"Missing, duplicate, or unexpected evaluations: expected {expected}, got {actual}")
    rows = [row for row in evaluations if int(row["step"]) in target]
    if not rows:
        raise ValueError("The fixed evaluation window is empty")
    for row in rows:
        if not np.isfinite([row["return"], row["normalized_score"]]).all():
            raise ValueError("Nonfinite policy evaluation")
    return {"benchmark_only": benchmark_only, "tail_start_step": tail_start,
            "evaluated_steps": target, "checkpoint_count": len(rows),
            "mean_return": float(np.mean([row["return"] for row in rows])),
            "mean_normalized_score": float(np.mean([row["normalized_score"] for row in rows])),
            "statistical_unit": "one training run, averaging the fixed window of checkpoints and episodes"}


def find_code_root(requested):
    if requested:
        candidates = [Path(requested)]
    else:
        candidates = [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]
    for path in candidates:
        if (path / "score_iql_bench" / "d4rl_iql.py").is_file():
            return path.resolve()
    raise ValueError("Could not find score_iql_bench/d4rl_iql.py; supply --code-root")


def package_versions():
    result = {}
    for package in ("numpy", "torch", "gym", "d4rl", "mujoco-py", "Cython"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--methods", "--method", nargs="+", required=True, dest="methods")
    p.add_argument("--legacy-env", "--env", required=True, dest="legacy_env")
    p.add_argument("--out", type=Path, required=True, help="Combined result JSON; also writes per-method result files")
    p.add_argument("--code-root", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--torch-threads", type=int, default=1)
    p.add_argument("--eval-interval", type=int, default=50_000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--tail-start", type=int, default=None, help="Inclusive evaluation window start; default ceil(0.8 * steps)")
    p.add_argument("--checkpoint-dir", type=Path)
    p.add_argument("--checkpoint-interval", type=int, default=50_000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--benchmark-only", action="store_true", help="Run a timing or smoke experiment with a shorter update budget")
    p.add_argument("--no-normalize-locomotion-rewards", action="store_false", dest="normalize_rewards")
    p.add_argument("--fixed-reward-scale", type=float, default=None,
                   help="Reward scale fitted on development data and shared by all test arms")
    p.set_defaults(normalize_rewards=True)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.steps <= 0 or args.eval_interval <= 0 or args.steps % args.eval_interval:
        raise ValueError("Positive steps must be an exact multiple of positive eval-interval")
    if args.eval_episodes < 1 or args.batch_size < 1 or args.torch_threads < 1 or args.checkpoint_interval < 1:
        raise ValueError("Episodes, batch size, threads, and checkpoint interval must be positive")
    if len(set(args.methods)) != len(args.methods):
        raise ValueError("Methods must be unique")
    if args.steps != 1_000_000 and not args.benchmark_only:
        raise ValueError("The full experiment protocol fixes 1M updates; use --benchmark-only for a shorter timing/exploratory run")
    if args.legacy_env in MAZE_ENVS:
        if args.normalize_rewards or args.fixed_reward_scale is not None:
            raise ValueError("Maze2D runs require --no-normalize-locomotion-rewards and no --fixed-reward-scale")
    elif not args.legacy_env.endswith("-v2"):
        raise ValueError("Allowed evaluators: legacy D4RL -v2 or maze2d-umaze[-dense]-v1")
    args.tail_start = args.tail_start if args.tail_start is not None else int(np.ceil(.8 * args.steps))
    if not 1 <= args.tail_start <= args.steps:
        raise ValueError("tail-start must lie in [1, steps]")
    root = find_code_root(args.code_root)
    sys.path.insert(0, str(root))
    import torch
    import gym
    import d4rl  # noqa: F401
    import d4rl.gym_mujoco  # noqa: F401
    import d4rl.pointmaze  # noqa: F401
    from score_iql_bench import d4rl_iql as iql

    torch.set_num_threads(args.torch_threads)
    torch.set_num_interop_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    # Avoid hardware-specific TF32 differences between parallel runs.
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    raw, ignored = load_observable_dataset(args.dataset)
    n = len(raw["observations"])
    labels = load_labels(args.labels, n)
    weights = load_weights(args.weights, args.methods, n)
    if args.fixed_reward_scale is not None:
        if not np.isfinite(args.fixed_reward_scale) or args.fixed_reward_scale <= 0:
            raise ValueError("fixed-reward-scale must be positive and finite")
        raw['rewards'] = raw['rewards'] * np.float32(args.fixed_reward_scale)
    dataset = iql.dataset_from_dict(raw, normalize_obs=True,
                                   normalize_locomotion_rewards=args.normalize_rewards and args.fixed_reward_scale is None,
                                   normalize_obs_with_next=False)
    if args.fixed_reward_scale is not None:
        dataset.reward_scale = args.fixed_reward_scale
    if len(dataset.observations) != n:
        raise ValueError("Unexpected transition filtering would misalign weights")
    checkpoint_dir = args.checkpoint_dir or args.out.parent / (args.out.stem + "_checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "dataset": str(args.dataset), "labels": str(args.labels), "weights": str(args.weights),
        "dataset_size": n, "legacy_env": args.legacy_env,
        "steps": args.steps, "seed": args.seed, "batch_size": args.batch_size, "device": args.device,
        "torch_threads": args.torch_threads, "eval_interval": args.eval_interval,
        "eval_episodes": args.eval_episodes, "tail_start": args.tail_start,
        "episode_seeds": list(range(args.seed + 10_000, args.seed + 10_000 + args.eval_episodes)),
        "benchmark_only": args.benchmark_only,
        "normalize_locomotion_rewards": args.normalize_rewards and args.fixed_reward_scale is None,
        "fixed_reward_scale": args.fixed_reward_scale,
        "normalization_reward_source": "frozen_development_only" if args.fixed_reward_scale is not None else "observed_rewards_only",
        "reward_scale": float(dataset.reward_scale),
        "normalize_obs_with_next": False, "weight_route": "actor_and_critic_same_weights",
        "evaluation_scope": "Maze2D; unscaled observed sparse/dense rewards" if args.legacy_env in MAZE_ENVS else "Legacy D4RL locomotion; fixed experimental protocol",
        "iql": {"discount": .99, "tau": .005, "expectile": .7, "beta": 3., "max_adv_weight": 100.,
                "hidden_dim": 256, "learning_rate": .0003, "actor_scheduler_total_steps": args.steps},
    }
    environment = {"python": sys.version, "platform": platform.platform(), "packages": package_versions(),
                   "torch_cuda": torch.version.cuda,
                   "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
                   "algorithm_file": str(Path(iql.__file__).resolve()), "ignored_dataset_fields": ignored}
    output = {"config": run_config, "environment": environment, "methods": {},
              "started_at_utc": datetime.now(timezone.utc).isoformat(), "status": "running"}
    original_evaluate = iql.evaluate_policy
    started = time.perf_counter()
    run_locks = []  # Keep handles live through training and output writes.
    for method in args.methods:
        run_locks.append(acquire_run_lock(checkpoint_dir, method))
        checkpoint = checkpoint_dir / f"{method}.pt"
        config_path = checkpoint_dir / f"{method}.config.json"
        partial_path = checkpoint_dir / f"{method}.progress.json"
        method_result_path = args.out.with_name(f"{args.out.stem}.{method}.json")
        config = {**run_config, "method": method}
        settings = {"config": config, "environment": environment,
                    "weight_audit": weight_audit(weights[method], labels)}
        if config_path.exists():
            previous = json.loads(config_path.read_text(encoding="utf-8"))
            if not args.resume:
                raise FileExistsError(f"Existing run found: {config_path}; choose a new output or --resume")
            if previous["config"] != config:
                raise ValueError(f"Resume configuration mismatch for {method}")
        elif checkpoint.exists():
            raise ValueError(f"Checkpoint has no saved run configuration: {checkpoint}")
        else:
            atomic_json(config_path, settings)
        resumed_step = 0
        if args.resume and checkpoint.exists():
            # Resume the local checkpoint after checking the saved configuration.
            previous_state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            resumed_step = int(previous_state["step"])
            del previous_state
        env = gym.make(args.legacy_env)
        if not hasattr(env, "get_normalized_score") or not hasattr(env, "seed"):
            env.close()
            raise RuntimeError("Evaluator must expose legacy seed() and D4RL get_normalized_score()")
        method_start = time.perf_counter()
        eval_calls = resumed_step // args.eval_interval
        evaluation_seconds = 0.0

        def paired_evaluate(*positional, **keywords):
            nonlocal eval_calls, evaluation_seconds
            if keywords.get("seed") != args.seed + 10_000:
                raise RuntimeError("Underlying IQL evaluator no longer uses the declared paired episode seeds")
            tick = time.perf_counter()
            row = original_evaluate(*positional, **keywords)
            evaluation_seconds += time.perf_counter() - tick
            eval_calls += 1
            progress = {"method": method, "step": eval_calls * args.eval_interval,
                        "result": row, "elapsed_seconds_this_process": time.perf_counter() - method_start,
                        "evaluation_seconds_this_process": evaluation_seconds,
                        "benchmark_only": args.benchmark_only}
            atomic_json(partial_path, progress)
            print(json.dumps(progress, allow_nan=False), flush=True)
            return row

        original_torch_save = torch.save

        def checkpoint_save(value, destination, *save_args, **save_kwargs):
            return atomic_checkpoint_save(original_torch_save, checkpoint, value, destination,
                                          *save_args, **save_kwargs)

        iql.evaluate_policy = paired_evaluate
        torch.save = checkpoint_save
        try:
            result = iql.train_iql_d4rl(
                env, dataset, sample_weights=weights[method], actor_sample_weights=weights[method],
                steps=args.steps, batch_size=args.batch_size, eval_interval=args.eval_interval,
                eval_episodes=args.eval_episodes, seed=args.seed, device=args.device,
                checkpoint_path=str(checkpoint), checkpoint_interval=args.checkpoint_interval,
                resume_from=str(checkpoint) if args.resume and checkpoint.exists() else None,
            )
        finally:
            torch.save = original_torch_save
            iql.evaluate_policy = original_evaluate
            env.close()
        elapsed = time.perf_counter() - method_start
        summary = fixed_window_summary(result["evaluations"], steps=args.steps, interval=args.eval_interval,
                                       tail_start=args.tail_start, benchmark_only=args.benchmark_only)
        method_payload = {**settings, "result": result, "fixed_window": summary,
                          "timing_this_process": {"total_seconds": elapsed, "evaluation_seconds": evaluation_seconds,
                              "training_and_checkpoint_seconds": elapsed - evaluation_seconds,
                              "updates_completed": args.steps - resumed_step,
                              "updates_per_second_including_checkpoint": (args.steps - resumed_step) / max(elapsed - evaluation_seconds, 1e-9)},
                          "resumed_from_step": resumed_step, "checkpoint": str(checkpoint), "status": "complete"}
        atomic_json(method_result_path, method_payload)
        output["methods"][method] = method_payload
        atomic_json(args.out, output)
    output["status"] = "complete"
    output["elapsed_seconds_this_process"] = time.perf_counter() - started
    output["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_json(args.out, output)
    print(json.dumps({"status": "complete", "out": str(args.out),
                      "fixed_windows": {key: row["fixed_window"] for key, row in output["methods"].items()}}, allow_nan=False), flush=True)
    for handle in run_locks:
        handle.close()  # flock is also automatically released if this process exits.


if __name__ == "__main__":
    main()
