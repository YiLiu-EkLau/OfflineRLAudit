import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from score_iql_bench.d4rl_iql import load_d4rl_dataset, load_npz_dataset, train_iql_d4rl


def import_d4rl_stack():
    try:
        import gym
        import d4rl  # noqa: F401
        import d4rl.gym_mujoco  # noqa: F401 - register locomotion even if optional mjrl is absent
    except ImportError as exc:
        raise SystemExit(
            "D4RL stack is not installed in this environment. "
            "See docs/ENVIRONMENT.md for the legacy Gym/D4RL/MuJoCo setup; expected modules are gym and d4rl. "
            f"Original import error: {exc}"
        )
    return gym


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="halfcheetah-medium-v2")
    parser.add_argument("--dataset-npz", type=Path, default=None)
    parser.add_argument(
        "--gymnasium-env",
        default=None,
        help="Optional Gymnasium environment used to evaluate a supplied NPZ dataset.",
    )
    parser.add_argument(
        "--legacy-env",
        default=None,
        help="Legacy Gym/D4RL environment used to evaluate a supplied NPZ dataset.",
    )
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-interval", type=int, default=5_000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--expectile", type=float, default=0.7)
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-normalize-obs", action="store_true")
    parser.add_argument(
        "--normalize-locomotion-rewards",
        action="store_true",
        help="Apply the official IQL 1000/(max return - min return) reward scale.",
    )
    parser.add_argument(
        "--ref-min-score",
        type=float,
        default=None,
        help="Optional D4RL random-policy reference return for normalized scoring.",
    )
    parser.add_argument(
        "--ref-max-score",
        type=float,
        default=None,
        help="Optional D4RL expert-policy reference return for normalized scoring.",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=0)
    parser.add_argument("--resume-from", type=Path, default=None)
    args = parser.parse_args()
    if args.gymnasium_env and args.legacy_env:
        raise SystemExit("choose exactly one of --gymnasium-env and --legacy-env")

    env = None
    if args.dataset_npz is None:
        gym = import_d4rl_stack()
        env = gym.make(args.env)
        if hasattr(env, "seed"):
            env.seed(args.seed)
        dataset = load_d4rl_dataset(env, normalize_obs=not args.no_normalize_obs)
    else:
        dataset = load_npz_dataset(
            str(args.dataset_npz),
            normalize_obs=not args.no_normalize_obs,
            normalize_locomotion_rewards=args.normalize_locomotion_rewards,
        )
        if args.legacy_env is not None:
            gym = import_d4rl_stack()
            env = gym.make(args.legacy_env)
            if hasattr(env, "seed"):
                env.seed(args.seed)
        elif args.gymnasium_env is not None:
            try:
                import gymnasium as gym
            except ImportError as exc:
                raise SystemExit(f"Gymnasium is required for --gymnasium-env: {exc}")
            env = gym.make(args.gymnasium_env)
    result = train_iql_d4rl(
        env,
        dataset,
        steps=args.steps,
        batch_size=args.batch_size,
        discount=args.discount,
        tau=args.tau,
        expectile=args.expectile,
        beta=args.beta,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
        device=args.device,
        ref_min_score=args.ref_min_score,
        ref_max_score=args.ref_max_score,
        checkpoint_path=str(args.checkpoint) if args.checkpoint is not None else None,
        checkpoint_interval=args.checkpoint_interval,
        resume_from=str(args.resume_from) if args.resume_from is not None else None,
    )
    payload = {
        "env": args.env,
        "gymnasium_env": args.gymnasium_env,
        "legacy_env": args.legacy_env,
        "evaluator_class": (
            "legacy_d4rl" if args.legacy_env else
            "gymnasium_approximate" if args.gymnasium_env else
            "legacy_d4rl" if args.dataset_npz is None else "none"
        ),
        "dataset_npz": str(args.dataset_npz) if args.dataset_npz is not None else None,
        "seed": args.seed,
        "steps": args.steps,
        "expectile": args.expectile,
        "beta": args.beta,
        "dataset_size": int(len(dataset.observations)),
        "reward_scale": dataset.reward_scale,
        "ref_min_score": args.ref_min_score,
        "ref_max_score": args.ref_max_score,
        "checkpoint": str(args.checkpoint) if args.checkpoint is not None else None,
        "resume_from": str(args.resume_from) if args.resume_from is not None else None,
        **result,
    }
    text = json.dumps(payload, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    if env is not None:
        env.close()


if __name__ == "__main__":
    main()
