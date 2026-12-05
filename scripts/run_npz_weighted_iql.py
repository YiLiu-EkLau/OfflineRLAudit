import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from score_iql_bench.d4rl_iql import load_npz_dataset, train_iql_d4rl
from score_iql_bench.detectors import (
    conditional_context_rank_score,
    conditional_z_score,
    crossfit_reward_residual,
    knn_support_score,
    pca_context_score,
    robust_scale,
    state_progress_context,
)
from score_iql_bench.npz_corruption import load_npz_dict


def make_scores(data, args):
    observations = data["observations"].astype(np.float32)
    actions = data["actions"].astype(np.float32)
    rewards = data["rewards"].astype(np.float32)
    features = np.concatenate([observations, actions], axis=1)
    support_features = {
        "state_action": features,
        "state": observations,
        "action": actions,
    }[args.resolved_support_features]
    support = knn_support_score(
        support_features, k=min(args.knn_k, max(1, len(support_features) - 2))
    )
    residual = crossfit_reward_residual(
        features,
        rewards,
        folds=args.folds,
        epochs=args.detector_epochs,
        seed=args.seed,
        device=args.device,
    )
    raw = robust_scale(residual)
    cond = conditional_z_score(residual, support, bins=args.bins)
    context = pca_context_score(observations) if args.context == "pca" else state_progress_context(observations)
    context_cond = conditional_context_rank_score(
        residual,
        support,
        context,
        support_bins=args.bins,
        context_bins=args.context_bins,
        min_bin=args.min_context_bin,
    )
    hybrid = (args.hybrid_alpha * raw + (1.0 - args.hybrid_alpha) * context_cond).astype(np.float32)
    return {
        "support": support,
        "raw_residual": raw,
        "conditional_residual": cond,
        "context_conditional": context_cond,
        "hybrid_context": hybrid,
    }


def make_weights(scores, corrupt_mask):
    support = scores["support"]
    raw = scores["raw_residual"]
    cond = scores["conditional_residual"]
    hybrid = scores["hybrid_context"]
    return {
        "iql": np.ones_like(support, dtype=np.float32),
        "support_only": np.exp(-2.4 * support).astype(np.float32),
        "residual_only": np.exp(-2.8 * raw).astype(np.float32),
        "scalar_fusion": np.exp(-1.8 * support - 2.4 * raw).astype(np.float32),
        "score_cond": np.exp(-2.8 * cond).astype(np.float32),
        "hybrid_context": np.exp(-2.8 * hybrid).astype(np.float32),
        "oracle_drop": (~corrupt_mask).astype(np.float32),
    }


def resolve_weight_route(method, weights):
    """Return critic/actor weights while keeping old method names compatible."""
    for suffix, route in (
        ("_critic", "critic_only"),
        ("_actor", "actor_only"),
        ("_both", "actor_and_critic"),
    ):
        if method.endswith(suffix):
            base = method[: -len(suffix)]
            break
    else:
        base = method
        route = "actor_and_critic"
    if base not in weights:
        raise KeyError(
            f"unknown method {method!r}; base method must be one of {sorted(weights)}"
        )
    ones = weights["iql"]
    if route == "critic_only":
        return base, route, weights[base], ones
    if route == "actor_only":
        return base, route, ones, weights[base]
    return base, route, weights[base], weights[base]


def normalized_weights(weights):
    weights = np.asarray(weights, dtype=np.float64)
    return weights / (weights.mean() + 1e-6)


def quadrant_weight_audit(critic_weights, actor_weights, labels):
    rare = labels["is_rare"].astype(bool)
    dense = labels["is_dense"].astype(bool)
    corrupt = labels["is_corrupt"].astype(bool)
    quadrants = {
        "rare_clean": rare & (~corrupt),
        "rare_corrupt": rare & corrupt,
        "dense_clean": dense & (~corrupt),
        "dense_corrupt": dense & corrupt,
    }
    critic = normalized_weights(critic_weights)
    actor = normalized_weights(actor_weights)
    report = {}
    for name, mask in quadrants.items():
        count = int(mask.sum())
        report[name] = {
            "count": count,
            "critic_mean_normalized_weight": float(critic[mask].mean()) if count else None,
            "actor_mean_normalized_weight": float(actor[mask].mean()) if count else None,
            "critic_mass_share": float(critic[mask].sum() / critic.sum()) if count else 0.0,
            "actor_mass_share": float(actor[mask].sum() / actor.sum()) if count else 0.0,
            "critic_downweight_fraction_below_0p5": float((critic[mask] < 0.5).mean()) if count else None,
            "actor_downweight_fraction_below_0p5": float((actor[mask] < 0.5).mean()) if count else None,
        }
    report["headline"] = {
        "rare_clean_critic_retained_weight": report["rare_clean"]["critic_mean_normalized_weight"],
        "rare_clean_actor_retained_weight": report["rare_clean"]["actor_mean_normalized_weight"],
        "dense_corrupt_critic_downweight_fraction": report["dense_corrupt"]["critic_downweight_fraction_below_0p5"],
        "dense_corrupt_actor_downweight_fraction": report["dense_corrupt"]["actor_downweight_fraction_below_0p5"],
    }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument(
        "--diagnostics",
        type=Path,
        default=None,
        help="Optional diagnostics JSON whose protocol validity is attached to this policy run.",
    )
    parser.add_argument(
        "--require-valid-protocol",
        action="store_true",
        help="Refuse training unless --diagnostics is supplied and protocol_valid is true.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["iql", "residual_only_both", "score_cond_both", "oracle_drop_both"],
        help=(
            "Base scores optionally suffixed by _critic, _actor, or _both. "
            "Unsuffixed names retain the historical actor-and-critic behavior."
        ),
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--detector-epochs", type=int, default=20)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--knn-k", type=int, default=20)
    parser.add_argument(
        "--support-features",
        choices=["auto", "state_action", "state", "action"],
        default="auto",
    )
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--context", choices=["progress", "pca"], default="pca")
    parser.add_argument("--context-bins", type=int, default=4)
    parser.add_argument("--min-context-bin", type=int, default=24)
    parser.add_argument("--hybrid-alpha", type=float, default=0.5)
    parser.add_argument("--eval-interval", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--gymnasium-env", default=None)
    parser.add_argument(
        "--legacy-env",
        default=None,
        help="Legacy Gym/D4RL environment ID for D4RL-v2 policy evaluation.",
    )
    parser.add_argument("--normalize-locomotion-rewards", action="store_true")
    parser.add_argument("--ref-min-score", type=float, default=None)
    parser.add_argument("--ref-max-score", type=float, default=None)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional directory for one resumable checkpoint per method.",
    )
    parser.add_argument("--checkpoint-interval", type=int, default=0)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume each method from its checkpoint in --checkpoint-dir.",
    )
    args = parser.parse_args()
    if args.gymnasium_env and args.legacy_env:
        raise SystemExit("choose exactly one of --gymnasium-env and --legacy-env")

    raw_data = load_npz_dict(str(args.dataset))
    labels = load_npz_dict(str(args.labels))
    if args.support_features == "auto":
        args.resolved_support_features = str(
            np.asarray(labels.get("support_feature_mode", np.asarray("state_action"))).item()
        )
    else:
        args.resolved_support_features = args.support_features
    diagnostics_payload = None
    protocol_valid = None
    if args.diagnostics is not None:
        diagnostics_payload = json.loads(args.diagnostics.read_text(encoding="utf-8"))
        protocol_valid = bool(diagnostics_payload["protocol_audit"]["protocol_valid"])
    if args.require_valid_protocol and protocol_valid is not True:
        raise SystemExit(
            "policy training rejected: --require-valid-protocol needs a diagnostics JSON "
            "with protocol_audit.protocol_valid=true"
        )
    dataset = load_npz_dataset(
        str(args.dataset),
        normalize_obs=True,
        normalize_locomotion_rewards=args.normalize_locomotion_rewards,
    )
    reference_actions = raw_data.get("actions_clean", raw_data["actions"]).astype(np.float32)
    masks = {
        "rare": labels["is_rare"].astype(bool),
        "dense": labels["is_dense"].astype(bool),
        "corrupt": labels["is_corrupt"].astype(bool),
        "clean": ~labels["is_corrupt"].astype(bool),
    }

    scores = make_scores(raw_data, args)
    corrupt_mask = labels["is_corrupt"].astype(bool)
    weights = make_weights(scores, corrupt_mask)
    env = None
    if args.legacy_env is not None:
        try:
            import gym
            import d4rl  # noqa: F401
            import d4rl.gym_mujoco  # noqa: F401 - isolate locomotion from optional mjrl
        except ImportError as exc:
            raise SystemExit(f"Legacy Gym and D4RL are required for --legacy-env: {exc}")
        env = gym.make(args.legacy_env)
        if hasattr(env, "seed"):
            env.seed(args.seed)
    elif args.gymnasium_env is not None:
        try:
            import gymnasium as gym
        except ImportError as exc:
            raise SystemExit(f"Gymnasium is required for --gymnasium-env: {exc}")
        env = gym.make(args.gymnasium_env)
    results = {}
    method_routes = {}
    weight_audit = {}
    for method in args.methods:
        base_method, route, critic_weights, actor_weights = resolve_weight_route(method, weights)
        method_routes[method] = {"base_method": base_method, "route": route}
        weight_audit[method] = quadrant_weight_audit(
            critic_weights, actor_weights, labels
        )
        method_checkpoint = (
            args.checkpoint_dir / f"{method}.pt"
            if args.checkpoint_dir is not None
            else None
        )
        result = train_iql_d4rl(
            env,
            dataset,
            sample_weights=critic_weights,
            actor_sample_weights=actor_weights,
            reference_actions=reference_actions,
            eval_masks=masks,
            steps=args.steps,
            batch_size=args.batch_size,
            eval_interval=args.eval_interval,
            eval_episodes=args.eval_episodes,
            seed=args.seed,
            device=args.device,
            ref_min_score=args.ref_min_score,
            ref_max_score=args.ref_max_score,
            checkpoint_path=(str(method_checkpoint) if method_checkpoint else None),
            checkpoint_interval=args.checkpoint_interval,
            resume_from=(
                str(method_checkpoint)
                if args.resume
                and method_checkpoint is not None
                and method_checkpoint.exists()
                else None
            ),
        )
        results[method] = result
    if env is not None:
        env.close()

    payload = {
        "dataset": str(args.dataset),
        "labels": str(args.labels),
        "diagnostics": str(args.diagnostics) if args.diagnostics is not None else None,
        "protocol_valid": protocol_valid,
        "steps": args.steps,
        "methods": args.methods,
        "method_routes": method_routes,
        "support_feature_mode": args.resolved_support_features,
        "weight_audit": weight_audit,
        "gymnasium_env": args.gymnasium_env,
        "legacy_env": args.legacy_env,
        "evaluator_class": (
            "legacy_d4rl" if args.legacy_env else
            "gymnasium_approximate" if args.gymnasium_env else "none"
        ),
        "reward_scale": dataset.reward_scale,
        "ref_min_score": args.ref_min_score,
        "ref_max_score": args.ref_max_score,
        "proxy": {name: result["proxy"] for name, result in results.items()},
        "evaluations": {name: result["evaluations"] for name, result in results.items()},
        "final": {name: result["final"] for name, result in results.items()},
        "losses": {name: result["losses"] for name, result in results.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["proxy"], indent=2))


if __name__ == "__main__":
    main()
