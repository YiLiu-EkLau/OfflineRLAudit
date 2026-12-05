import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from score_iql_bench.d4rl_iql import load_npz_dataset
from score_iql_bench.riql import train_riql_d4rl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gymnasium-env", default=None)
    parser.add_argument(
        "--legacy-env",
        default=None,
        help="Legacy Gym/D4RL environment ID for D4RL-v2 policy evaluation.",
    )
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-interval", type=int, default=10_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--expectile", type=float, default=0.7)
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--quantile", type=float, default=0.25)
    parser.add_argument("--huber-sigma", type=float, default=1.0)
    parser.add_argument("--num-critics", type=int, default=5)
    parser.add_argument("--normalize-locomotion-rewards", action="store_true")
    parser.add_argument("--ref-min-score", type=float, default=None)
    parser.add_argument("--ref-max-score", type=float, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=0)
    parser.add_argument("--resume-from", type=Path, default=None)
    args = parser.parse_args()
    if args.gymnasium_env and args.legacy_env:
        raise SystemExit("choose exactly one of --gymnasium-env and --legacy-env")

    dataset = load_npz_dataset(
        str(args.dataset),
        normalize_obs=True,
        normalize_locomotion_rewards=args.normalize_locomotion_rewards,
        normalize_obs_with_next=True,
    )
    env = None
    if args.legacy_env:
        try:
            import gym
            import d4rl  # noqa: F401
            import d4rl.gym_mujoco  # noqa: F401 - isolate locomotion from optional mjrl
        except ImportError as exc:
            raise SystemExit(f"Legacy Gym and D4RL are required for --legacy-env: {exc}")
        env = gym.make(args.legacy_env)
        if hasattr(env, "seed"):
            env.seed(args.seed)
    elif args.gymnasium_env:
        import gymnasium as gym
        env = gym.make(args.gymnasium_env)
    result = train_riql_d4rl(
        env,
        dataset,
        steps=args.steps,
        batch_size=args.batch_size,
        expectile=args.expectile,
        beta=args.beta,
        quantile=args.quantile,
        huber_sigma=args.huber_sigma,
        num_critics=args.num_critics,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
        device=args.device,
        ref_min_score=args.ref_min_score,
        ref_max_score=args.ref_max_score,
        checkpoint_path=str(args.checkpoint) if args.checkpoint else None,
        checkpoint_interval=args.checkpoint_interval,
        resume_from=str(args.resume_from) if args.resume_from else None,
    )
    payload = {
        "dataset": str(args.dataset),
        "gymnasium_env": args.gymnasium_env,
        "legacy_env": args.legacy_env,
        "evaluator_class": (
            "legacy_d4rl" if args.legacy_env else
            "gymnasium_approximate" if args.gymnasium_env else "none"
        ),
        "seed": args.seed,
        "steps": args.steps,
        "reward_scale": dataset.reward_scale,
        "observation_normalization": "observations_and_next_observations",
        "ref_min_score": args.ref_min_score,
        "ref_max_score": args.ref_max_score,
        **result,
    }
    rendered = json.dumps(payload, indent=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if env is not None:
        env.close()


if __name__ == "__main__":
    main()
