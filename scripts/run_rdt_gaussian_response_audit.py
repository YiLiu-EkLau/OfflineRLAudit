"""Audit the published RDT Gaussian-weight path on indexed NPZ trajectories.

The model architecture is imported from the official RDT repository.  The
response is actual loss attenuation, 1 - exp(-coef * per-token MSE).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.algorithms.common import load_decision_transformer
from score_iql_bench.detectors import detector_report
from score_iql_bench.npz_corruption import load_npz_dict


def discounted_cumsum(values: np.ndarray) -> np.ndarray:
    result = np.zeros_like(values, dtype=np.float32)
    running = 0.0
    for index in range(len(values) - 1, -1, -1):
        running = float(values[index]) + running
        result[index] = running
    return result


class IndexedTrajectories:
    def __init__(self, data: dict, seq_len: int, reward_scale: float):
        self.seq_len = seq_len
        self.reward_scale = reward_scale
        observations = data["observations"].astype(np.float32)
        actions = data["actions"].astype(np.float32)
        rewards = data["rewards"].astype(np.float32)
        boundaries = data["terminals"].astype(bool) | data["timeouts"].astype(bool)
        self.state_mean = observations.mean(0, keepdims=True)
        self.state_std = observations.std(0, keepdims=True) + 1e-6
        self.trajectories = []
        start = 0
        for end in np.flatnonzero(boundaries):
            stop = int(end) + 1
            indices = np.arange(start, stop, dtype=np.int64)
            reward = rewards[start:stop]
            self.trajectories.append({
                "states": ((observations[start:stop] - self.state_mean) / self.state_std).astype(np.float32),
                "actions": actions[start:stop],
                "rewards": (reward * reward_scale).reshape(-1, 1).astype(np.float32),
                "returns": (discounted_cumsum(reward) * reward_scale).reshape(-1, 1),
                "indices": indices,
            })
            start = stop
        if start < len(rewards):
            indices = np.arange(start, len(rewards), dtype=np.int64)
            reward = rewards[start:]
            self.trajectories.append({
                "states": ((observations[start:] - self.state_mean) / self.state_std).astype(np.float32),
                "actions": actions[start:],
                "rewards": (reward * reward_scale).reshape(-1, 1).astype(np.float32),
                "returns": (discounted_cumsum(reward) * reward_scale).reshape(-1, 1),
                "indices": indices,
            })
        self.lengths = np.asarray([len(x["indices"]) for x in self.trajectories], dtype=np.int64)
        self.probability = self.lengths / self.lengths.sum()

    def _window(self, trajectory_id: int, start: int) -> tuple[np.ndarray, ...]:
        trajectory = self.trajectories[trajectory_id]
        stop = min(start + self.seq_len, len(trajectory["indices"]))
        length = stop - start
        arrays = []
        for key in ("states", "actions", "returns", "rewards"):
            value = trajectory[key][start:stop]
            pad = [(0, self.seq_len - length)] + [(0, 0)] * (value.ndim - 1)
            arrays.append(np.pad(value, pad).astype(np.float32))
        time_steps = np.arange(start, start + self.seq_len, dtype=np.int64)
        mask = np.zeros(self.seq_len, dtype=bool)
        mask[:length] = True
        indices = np.full(self.seq_len, -1, dtype=np.int64)
        indices[:length] = trajectory["indices"][start:stop]
        return (*arrays, time_steps, mask, indices)

    def random_batch(self, batch_size: int, rng: np.random.Generator, device: str):
        ids = rng.choice(len(self.trajectories), size=batch_size, p=self.probability)
        windows = [self._window(int(i), int(rng.integers(0, self.lengths[i]))) for i in ids]
        columns = list(zip(*windows))
        return [torch.as_tensor(np.stack(column), device=device) for column in columns]

    def audit_batches(self, batch_size: int, device: str):
        windows = []
        for trajectory_id, length in enumerate(self.lengths):
            for start in range(0, int(length), self.seq_len):
                windows.append(self._window(trajectory_id, start))
        for begin in range(0, len(windows), batch_size):
            columns = list(zip(*windows[begin : begin + batch_size]))
            yield [torch.as_tensor(np.stack(column), device=device) for column in columns]


@torch.no_grad()
def audit_checkpoint(model, trajectories, n, action_coef, reward_coef, batch_size, device):
    action_response = np.full(n, np.nan, dtype=np.float32)
    reward_response = np.full(n, np.nan, dtype=np.float32)
    model.eval()
    for states, actions, returns, rewards, times, mask, indices in trajectories.audit_batches(batch_size, device):
        predicted_actions, predicted_rewards = model(
            states=states,
            actions=actions,
            returns_to_go=returns,
            time_steps=times,
            padding_mask=~mask,
        )
        action_diff = (predicted_actions - actions).pow(2).mean(-1)
        reward_diff = (predicted_rewards - rewards).pow(2).mean(-1)
        action_attenuation = 1.0 - torch.exp(-action_coef * action_diff)
        reward_attenuation = 1.0 - torch.exp(-reward_coef * reward_diff)
        valid = mask & (indices >= 0)
        flat_indices = indices[valid].cpu().numpy()
        action_response[flat_indices] = action_attenuation[valid].cpu().numpy()
        reward_response[flat_indices] = reward_attenuation[valid].cpu().numpy()
    if not np.isfinite(action_response).all() or not np.isfinite(reward_response).all():
        raise RuntimeError("RDT audit did not score every transition exactly once")
    return action_response, reward_response


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--audit-steps", type=int, nargs="+", default=[10_000, 25_000, 50_000])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--audit-batch-size", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=20)
    parser.add_argument("--reward-scale", type=float, default=0.001)
    parser.add_argument("--action-coef", type=float, default=1.0)
    parser.add_argument("--reward-coef", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    DecisionTransformer = load_decision_transformer(args.official_root.resolve())

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data = load_npz_dict(str(args.dataset))
    labels = load_npz_dict(str(args.labels))
    trajectories = IndexedTrajectories(data, args.seq_len, args.reward_scale)
    state_dim = data["observations"].shape[1]
    action_dim = data["actions"].shape[1]
    model = DecisionTransformer(
        state_dim=state_dim,
        action_dim=action_dim,
        seq_len=args.seq_len,
        episode_len=int(max(1000, trajectories.lengths.max())),
        embedding_dim=128,
        num_layers=3,
        num_heads=1,
        attention_dropout=0.0,
        residual_dropout=0.1,
        embedding_dropout=0.2,
        mlp_embedding=False,
        mlp_head=False,
        mlp_reward=True,
        predict_reward=True,
        embed_order="rsa",
    ).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min((step + 1) / 10_000, 1.0))
    audit_steps = sorted(set(args.audit_steps + [args.steps]))
    payload = {
        "dataset": str(args.dataset),
        "labels": str(args.labels),
        "seed": args.seed,
        "steps": args.steps,
        "response_semantics": "actual Gaussian WMSE attenuation: 1-exp(-coef*per-token MSE)",
        "external_dependency": "RDT implementation released with Xu et al. (ICLR 2025)",
        "checkpoints": {},
    }
    is_rare = labels["is_rare"].astype(bool)
    is_dense = labels["is_dense"].astype(bool)
    is_corrupt = labels["is_corrupt"].astype(bool)
    support = labels["design_support_score"].astype(np.float32)

    for step in range(1, args.steps + 1):
        model.train()
        states, actions, returns, rewards, times, mask, _ = trajectories.random_batch(
            args.batch_size, rng, args.device
        )
        predicted_actions, predicted_rewards = model(
            states=states, actions=actions, returns_to_go=returns,
            time_steps=times, padding_mask=~mask,
        )
        action_diff = (predicted_actions - actions.detach()).pow(2).mean(-1, keepdim=True)
        reward_diff = (predicted_rewards - rewards.detach()).pow(2).mean(-1, keepdim=True)
        with torch.no_grad():
            action_weight = torch.exp(-args.action_coef * action_diff.detach())
            reward_weight = torch.exp(-args.reward_coef * reward_diff.detach())
        mask_float = mask.unsqueeze(-1).float()
        action_loss = ((predicted_actions - actions.detach()).pow(2) * action_weight * mask_float).mean()
        reward_loss = ((predicted_rewards - rewards.detach()).pow(2) * reward_weight * mask_float).mean()
        loss = action_loss + reward_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.25)
        optimizer.step()
        scheduler.step()

        if step in audit_steps:
            action_response, reward_response = audit_checkpoint(
                model, trajectories, len(is_rare), args.action_coef, args.reward_coef,
                args.audit_batch_size, args.device,
            )
            report = detector_report(
                {"action_attenuation": action_response, "reward_attenuation": reward_response},
                is_rare, is_corrupt, is_dense,
                support_score=support,
                support_match_mode="caliper",
                support_match_caliper=0.02,
            )
            payload["checkpoints"][str(step)] = {
                "loss": float(loss.item()),
                "action_attenuation": report["action_attenuation"],
                "reward_attenuation": report["reward_attenuation"],
            }
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({
                "step": step,
                "loss": float(loss.item()),
                "action_auc": report["action_attenuation"]["corruption_auc"],
                "rec_fir": report["action_attenuation"]["rare_clean_fpr"],
                "dec_recall": report["action_attenuation"]["dense_corrupt_recall"],
            }))


if __name__ == "__main__":
    main()
