"""Out-of-sample support semantics and their effect on a frozen audit.

Run --self-test without torch, or --out DIR for the configured grid.
Experiment settings are recorded by protocol(); output folders reject incompatible configurations.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
from pathlib import Path
import platform
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit, logsumexp, ndtr, ndtri
from scipy.stats import rankdata, spearmanr, t

VERSION = "support-truth-v1"
WEIGHTS = np.array([.50, .25, .15, .10])
LOG2PI = math.log(2 * math.pi)


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def finite(value):
    value = float(value)
    return value if np.isfinite(value) else None


def ranks(x):
    return ((rankdata(x, method="average") - .5) / len(x)).astype(np.float64)


def jaccard(a, b):
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 1.0


def normal_logpdf(x, mean=0., sd=1.):
    return -.5 * ((x - mean) / sd) ** 2 - np.log(sd) - .5 * LOG2PI


def truncated_sample(rng, n, sd, width):
    lo, hi = ndtr(-width / sd), ndtr(width / sd)
    return sd * ndtri(rng.uniform(lo, hi, n))


def truncated_logpdf(x, sd, width):
    val = normal_logpdf(x, sd=sd) - np.log(ndtr(width / sd) - ndtr(-width / sd))
    return np.where(np.abs(x) <= width + 1e-12, val, -np.inf)


def distribution_spec(dim, intrinsic):
    """An isometric state embedding preserves the intrinsic reference density."""
    state_latent = 6 if intrinsic == "fixed8" else dim - 2
    if state_latent == dim - 2:
        embedding = np.eye(state_latent)
    else:
        rng = np.random.default_rng(70000 + dim)
        embedding, _ = np.linalg.qr(rng.normal(size=(dim - 2, state_latent)))
    return state_latent, embedding


def sample_distribution(n, dim, intrinsic, family, seed):
    rng = np.random.default_rng(seed)
    ds, embedding = distribution_spec(dim, intrinsic)
    component = rng.choice(4, n, p=WEIGHTS)
    z = rng.normal(size=(n, ds))
    if family == "gaussian_mixture":
        means = np.array([-2.4, -.8, .8, 2.4])
        state_sd = .85
        z[:, 0] = means[component] + state_sd * z[:, 0]
        offset = np.array([-1.8, 1.8, -1.8, 1.8])
        a = rng.normal(size=(n, 2))
        a[:, 0] = .6 * z[:, 0] + offset[component] + .65 * a[:, 0]
        a[:, 1] = .3 * z[:, 1] + (.3 * (component - 1.5)) + .8 * a[:, 1]
    elif family == "separated_slabs":
        centers = np.array([-4.5, -1.5, 1.5, 4.5])
        z[:, 0] = centers[component] + truncated_sample(rng, n, .35, .8)
        sign = np.where(rng.random(n) < expit(.7 * z[:, 1]), 1., -1.)
        a = rng.normal(size=(n, 2))
        a[:, 0] = .4 * z[:, 0] + 1.7 * sign + truncated_sample(rng, n, .22, .5)
        a[:, 1] = .3 * z[:, 1] + .65 * a[:, 1]
    else:
        raise ValueError(family)
    states = z @ embedding.T
    # Preserve generating precision for the compact-support oracle; estimators
    # explicitly cast to float32 below, as in the benchmark implementation.
    return states, a, z, component


def oracle_logdensities(z, actions, family):
    """Return log p(s,a), log p(a|s), each in its proper reference measure.

    For fixed8, p(s,a) means intrinsic 8-D density, not an ambient Lebesgue
    density. The state embedding has orthonormal columns and unit Jacobian.
    """
    a = np.asarray(actions, dtype=np.float64)
    common_state = normal_logpdf(z[:, 1:]).sum(axis=1)
    if family == "gaussian_mixture":
        means = np.array([-2.4, -.8, .8, 2.4])
        state_terms = np.log(WEIGHTS)[None, :] + normal_logpdf(z[:, :1], means[None, :], .85)
        action_terms = normal_logpdf(a[:, :1], .6 * z[:, :1] + np.array([-1.8, 1.8, -1.8, 1.8]), .65)
        action_terms += normal_logpdf(a[:, 1:2], .3 * z[:, 1:2] + .3 * (np.arange(4) - 1.5), .8)
        log_state_partial = logsumexp(state_terms, axis=1)
        log_joint_partial = logsumexp(state_terms + action_terms, axis=1)
        return common_state + log_joint_partial, log_joint_partial - log_state_partial
    centers = np.array([-4.5, -1.5, 1.5, 4.5])
    state_terms = np.log(WEIGHTS)[None, :] + truncated_logpdf(z[:, :1] - centers[None, :], .35, .8)
    log_state = common_state + logsumexp(state_terms, axis=1)
    prob = expit(.7 * z[:, 1])
    action_centered = a[:, 0] - .4 * z[:, 0]
    log_cond = logsumexp(np.column_stack([
        np.log(prob) + truncated_logpdf(action_centered - 1.7, .22, .5),
        np.log1p(-prob) + truncated_logpdf(action_centered + 1.7, .22, .5),
    ]), axis=1)
    log_cond += normal_logpdf(a[:, 1], .3 * z[:, 1], .65)
    return log_state + log_cond, log_cond


def projected_knn(fit, query, workers=4, k=21):
    """Held-out counterpart of paper k=20's 21st non-self-neighbor rule.

    Moments and QR projection are fitted on fit only; query has no self-match.
    """
    start = time.perf_counter()
    fit = np.asarray(fit, dtype=np.float32)
    query = np.asarray(query, dtype=np.float32)
    mean = fit.mean(axis=0, keepdims=True)
    sd = fit.std(axis=0, keepdims=True) + 1e-6
    xf = (fit - mean) / sd
    xq = (query - mean) / sd
    if fit.shape[1] > 8:
        matrix = np.random.default_rng(0).normal(size=(fit.shape[1], 8)).astype(np.float32)
        matrix, _ = np.linalg.qr(matrix)
        xf = (xf @ matrix).astype(np.float32)
        xq = (xq @ matrix).astype(np.float32)
    tree = cKDTree(xf)
    distances, _ = tree.query(xq, k=[min(k, len(fit))], workers=workers)
    return np.log1p(distances[:, 0]), time.perf_counter() - start


def gaussian_behavior(fit_s, fit_a, query_s, query_a, epochs, seed, device, threads):
    """Paper architecture/objective with a stricter independent holdout.

    Three fit folds: each of three networks trains on 2/3 of fit, and scores
    one disjoint third of query. No query observation is used in any fit or
    preprocessing statistic. This is not an estimate of ambient joint density.
    """
    import torch
    from torch import nn
    fit_s = np.asarray(fit_s, dtype=np.float32)
    fit_a = np.asarray(fit_a, dtype=np.float32)
    query_s = np.asarray(query_s, dtype=np.float32)
    query_a = np.asarray(query_a, dtype=np.float32)
    torch.set_num_threads(threads)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; refusing silent CPU fallback")
    start = time.perf_counter()
    output = np.empty(len(query_s), dtype=np.float64)
    fit_parts = np.array_split(np.random.default_rng(seed).permutation(len(fit_s)), 3)
    query_parts = np.array_split(np.random.default_rng(seed + 1).permutation(len(query_s)), 3)
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Sequential(nn.Linear(fit_s.shape[1], 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU())
            self.mean = nn.Linear(128, 2)
            self.log_std = nn.Linear(128, 2)
        def forward(self, x):
            h = self.backbone(x)
            return self.mean(h), self.log_std(h).clamp(-5., 2.)
    losses = []
    for fold in range(3):
        train = np.concatenate([part for i, part in enumerate(fit_parts) if i != fold])
        held = query_parts[fold]
        sm = fit_s[train].mean(axis=0, keepdims=True)
        ss = fit_s[train].std(axis=0, keepdims=True) + 1e-6
        am = fit_a[train].mean(axis=0, keepdims=True)
        ast = fit_a[train].std(axis=0, keepdims=True) + 1e-6
        torch.manual_seed(seed + fold)
        model = Model().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        xt = torch.as_tensor((fit_s[train] - sm) / ss, device=device)
        yt = torch.as_tensor((fit_a[train] - am) / ast, device=device)
        for _ in range(epochs):
            order = torch.randperm(len(train), device=device)
            for pos in range(0, len(train), 512):
                ix = order[pos:pos + 512]
                mu, logs = model(xt[ix])
                loss = .5 * ((yt[ix] - mu).square() * torch.exp(-2 * logs) + 2 * logs + LOG2PI).sum(dim=1).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        losses.append(float(loss.detach().cpu()))
        with torch.no_grad():
            for pos in range(0, len(held), 8192):
                ix = held[pos:pos + 8192]
                x = torch.as_tensor((query_s[ix] - sm) / ss, device=device)
                y = torch.as_tensor((query_a[ix] - am) / ast, device=device)
                mu, logs = model(x)
                value = .5 * ((y - mu).square() * torch.exp(-2 * logs) + 2 * logs + LOG2PI).sum(dim=1)
                # Include density Jacobian; necessary when comparing folds.
                output[ix] = value.cpu().numpy() + np.log(ast).sum()
        del model, optimizer, xt, yt
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return output, {"seconds": time.perf_counter() - start, "last_minibatch_nll": losses,
                    "folds": 3, "fit_rows_per_network": [len(fit_s) - len(x) for x in fit_parts],
                    "query_rows_per_network": [len(x) for x in query_parts]}


def reward_design(states, actions):
    # Fully observable fixed response, independent of density truth/labels.
    return .35 * states[:, 0] + .25 * actions[:, 0] - .15 * actions[:, 1]


def fit_response(fit_s, fit_a, eval_s, eval_a, seed):
    rng = np.random.default_rng(seed)
    fit_noise = (.3 + .15 * np.abs(fit_s[:, 0])) * rng.normal(size=len(fit_s))
    reward = reward_design(fit_s, fit_a) + fit_noise
    x = np.column_stack([np.ones(len(fit_s)), fit_s, fit_a]).astype(np.float64)
    xe = np.column_stack([np.ones(len(eval_s)), eval_s, eval_a]).astype(np.float64)
    # Ridge ensures the low-dimensional embedding's collinearity is harmless.
    coef = np.linalg.solve(x.T @ x + 1e-4 * np.eye(x.shape[1]), x.T @ reward)
    clean = reward_design(eval_s, eval_a) + (.3 + .15 * np.abs(eval_s[:, 0])) * rng.normal(size=len(eval_s))
    return clean, xe @ coef


def conditional_rank(residual, support_rank):
    result = np.empty(len(residual), dtype=np.float64)
    for b in range(10):
        mask = (support_rank >= b / 10) & (support_rank < (b + 1) / 10)
        result[mask] = ranks(residual[mask])
    return result


def top_budget(score, budget=.12):
    target = budget * len(score)
    boundary = np.partition(score, len(score) - int(np.ceil(target)))[len(score) - int(np.ceil(target))]
    above, tied = score > boundary, score == boundary
    phi = above.astype(np.float64)
    phi[tied] = (target - above.sum()) / tied.sum()
    return phi


def fixed_fir_phi(score, negative, target=.1):
    """Tie-neutral threshold giving exactly target mean intervention on REC."""
    values = score[negative]
    if not len(values):
        raise ValueError("Empty REC")
    count = target * len(values)
    boundary = np.partition(values, len(values) - int(np.ceil(count)))[len(values) - int(np.ceil(count))]
    above, tied = score > boundary, score == boundary
    phi = above.astype(np.float64)
    phi[tied] = (count - np.count_nonzero(above & negative)) / np.count_nonzero(tied & negative)
    return phi


def matched_pairs(support, rec, dec, caliper=.0025):
    ia = np.flatnonzero(rec)
    ib = np.flatnonzero(dec)
    ia = ia[np.argsort(support[ia], kind="stable")]
    ib = ib[np.argsort(support[ib], kind="stable")]
    aa, bb, i, j = [], [], 0, 0
    while i < len(ia) and j < len(ib):
        gap = support[ia[i]] - support[ib[j]]
        if abs(gap) <= caliper:
            aa.append(ia[i]); bb.append(ib[j]); i += 1; j += 1
        elif gap < 0:
            i += 1
        else:
            j += 1
    return np.array(aa, dtype=int), np.array(bb, dtype=int)


def cohorts(u, corrupt, priority):
    rare = (u >= .55) & ~corrupt
    ix = np.flatnonzero(rare)
    count = int(round(.08 * len(u)))
    if len(ix) < count:
        raise ValueError("Not enough rare clean rows")
    selected = ix[np.argsort(priority[ix], kind="stable")[:count]]
    rec = np.zeros(len(u), dtype=bool)
    rec[selected] = True
    return rec, (u <= .75) & corrupt


def auc(score, corrupt):
    r = rankdata(score)
    p = int(corrupt.sum()); n = len(score) - p
    return float((r[corrupt].sum() - p * (p + 1) / 2) / (p * n))


def compare_support(estimated, oracle, corrupt):
    er, ur = ranks(estimated), ranks(oracle)
    ans = {"spearman": finite(spearmanr(estimated, oracle).statistic),
           "corrupt_spearman": finite(spearmanr(estimated[corrupt], oracle[corrupt]).statistic),
           "percentile_mae": float(np.abs(er - ur).mean())}
    for name, q, op in [("rare", .55, np.greater_equal), ("dense", .75, np.less_equal)]:
        e, u = op(er, q), op(ur, q)
        boundary = np.abs(ur - q) <= .02
        ans[name + "_jaccard"] = jaccard(e, u)
        ans[name + "_flip_fraction"] = float(np.mean(e != u))
        ans[name + "_boundary_flip_fraction"] = float(np.mean(e[boundary] != u[boundary]))
    return ans


def audit_world(target, estimated_nll, oracle_nll, knn, behavior, clean_reward, predicted, seed):
    n = len(oracle_nll)
    rng = np.random.default_rng(seed)
    oracle_u, estimated_u = ranks(oracle_nll), ranks(estimated_nll)
    dense = np.flatnonzero(oracle_u <= .75)
    corrupt = np.zeros(n, dtype=bool)
    corrupt[rng.choice(dense, int(round(.12 * n)), replace=False)] = True
    shift = np.where(rng.random(n) < .5, -1., 1.)
    observed_reward = clean_reward + shift * corrupt
    residual = np.abs(observed_reward - predicted)
    priority = rng.random(n)
    rr, rd = cohorts(oracle_u, corrupt, priority)
    er, ed = cohorts(estimated_u, corrupt, priority)
    score = {"raw_residual": residual,
             "conditional_joint": conditional_rank(residual, ranks(knn)),
             "conditional_behavior": conditional_rank(residual, ranks(behavior)),
             "support_penalty": ranks(residual) + .5 * ranks(knn)}
    rp = matched_pairs(oracle_u, rr, rd)
    ep = matched_pairs(estimated_u, er, ed)
    result = {"target": target, "corrupt_n": int(corrupt.sum()),
              "coordinate": compare_support(estimated_nll, oracle_nll, corrupt),
              "rec_jaccard": jaccard(rr, er), "dec_jaccard": jaccard(rd, ed),
              "rec_oracle_n": int(rr.sum()), "rec_estimated_n": int(er.sum()),
              "dec_oracle_n": int(rd.sum()), "dec_estimated_n": int(ed.sum()),
              "oracle_matched_n": len(rp[0]), "estimated_matched_n": len(ep[0]),
              "oracle_matching_gate": len(rp[0]) >= max(100, int(.05 * min(rr.sum(), rd.sum()))),
              "estimated_matching_gate": len(ep[0]) >= max(100, int(.05 * min(er.sum(), ed.sum()))),
              "matched_true_mean_gap_under_estimated": finite(np.mean(np.abs(oracle_u[ep[0]] - oracle_u[ep[1]]))) if len(ep[0]) else None,
              "methods": {}}
    for name, s in score.items():
        phi = top_budget(s)
        rf, ef = fixed_fir_phi(s, rr), fixed_fir_phi(s, er)
        def conc(pair):
            delta = s[pair[1]] - s[pair[0]]
            return float(np.mean((delta > 0) + .5 * (delta == 0))) if len(delta) else None
        item = {"pooled_auc": auc(s, corrupt),
                "oracle_fir_budget12": float(phi[rr].mean()), "estimated_fir_budget12": float(phi[er].mean()),
                "oracle_recall_budget12": float(phi[rd].mean()), "estimated_recall_budget12": float(phi[ed].mean()),
                "oracle_recall_fir10": float(rf[rd].mean()), "estimated_recall_fir10": float(ef[ed].mean()),
                "true_fir_of_estimated_fir10_rule": float(ef[rr].mean()),
                "true_recall_of_estimated_fir10_rule": float(ef[rd].mean()),
                "oracle_global_budget_at_fir10": float(rf.mean()), "estimated_global_budget_at_fir10": float(ef.mean()),
                "oracle_mcc": conc(rp), "estimated_mcc": conc(ep)}
        for key in ["fir_budget12", "recall_budget12", "recall_fir10"]:
            item[key + "_error"] = item["estimated_" + key] - item["oracle_" + key]
        result["methods"][name] = item
    names = list(score)
    true_rec = np.array([result["methods"][x]["oracle_recall_fir10"] for x in names])
    est_rec = np.array([result["methods"][x]["estimated_recall_fir10"] for x in names])
    result["method_rank_spearman"] = finite(spearmanr(true_rec, est_rec).statistic)
    pairs = list(itertools.combinations(range(len(names)), 2))
    result["pair_order_agreement"] = float(np.mean([np.sign(true_rec[i] - true_rec[j]) == np.sign(est_rec[i] - est_rec[j]) for i, j in pairs]))
    result["top_method_agreement"] = bool(np.argmax(true_rec) == np.argmax(est_rec))
    return result, {"corrupt": corrupt, "reference_rec": rr, "estimated_rec": er, "estimated_dec": ed, **score}


def protocol(args):
    return {"version": VERSION,
            "dims": args.dims, "families": args.families, "intrinsics": args.intrinsics, "seeds": args.seeds,
            "n_fit": args.n_fit, "n_eval": args.n_eval, "epochs": args.epochs, "device": args.device,
            "workers": args.workers, "threads": args.threads,
            "reference_measure": "fixed8: 8-D intrinsic Hausdorff volume under isometric state embedding; full: ambient Lebesgue volume",
            "density_targets": {"projected_knn": "joint p(s,a)", "gaussian_behavior": "conditional p(a|s)"},
            "knn": {"standardization": "fit-only", "projection_dim": 8, "projection_seed": 0, "neighbor_ordinal": 21},
            "behavior": {"architecture": "128-SiLU-128-SiLU, diagonal Gaussian heads", "folds": 3,
                         "fit": "each net uses 2/3 of independent fit batch; scores disjoint 1/3 of evaluation batch",
                         "optimizer": "AdamW lr3e-4 weight_decay1e-4", "batch_size": 512,
                         "jacobian": "action standardization Jacobian included to make fold NLL comparable"},
            "audit": {"rare_q": .55, "dense_q": .75, "rec_fraction": .08, "corruption_fraction": .12,
                      "corruption": "independent +/-1 reward shift in target-specific oracle dense pool",
                      "response_fit": "clean independent fit data; ridge linear response; no oracle density inputs",
                      "candidates": ["raw_residual", "conditional_joint", "conditional_behavior", "support_penalty"],
                      "global_budget": .12, "fir": .10, "caliper_percentile": .0025,
                      "matching_gate": "at least max(100,5% of smaller cohort) pairs; failed cells retained"},
            "scope": "Synthetic support semantics and audit error across dimensions and distribution families. Dim8 fixed8/full are equivalence controls."}


def run_cell(args, dim, family, intrinsic, seed):
    started = time.perf_counter()
    fs, fa, _, _ = sample_distribution(args.n_fit, dim, intrinsic, family, 100000 + seed)
    es, ea, ez, _ = sample_distribution(args.n_eval, dim, intrinsic, family, 200000 + seed)
    truth_joint, truth_cond = oracle_logdensities(ez, ea, family)
    if not np.isfinite(truth_joint).all() or not np.isfinite(truth_cond).all():
        raise AssertionError("Generated sample outside its known support")
    knn, knn_seconds = projected_knn(np.column_stack([fs, fa]), np.column_stack([es, ea]), args.workers)
    behavior, behavior_info = gaussian_behavior(fs, fa, es, ea, args.epochs, 300000 + seed, args.device, args.threads)
    clean_reward, predicted = fit_response(fs, fa, es, ea, 400000 + seed)
    joint, joint_arrays = audit_world("joint", knn, -truth_joint, knn, behavior, clean_reward, predicted, 500000 + seed)
    conditional, cond_arrays = audit_world("conditional", behavior, -truth_cond, knn, behavior, clean_reward, predicted, 600000 + seed)
    record = {"dim": dim, "intrinsic": intrinsic, "intrinsic_dim": 8 if intrinsic == "fixed8" else dim,
              "family": family, "seed": seed, "dim8_equivalence_control": dim == 8,
              "n_fit": args.n_fit, "n_eval": args.n_eval,
              "timing": {"knn_seconds": knn_seconds, "behavior": behavior_info, "wall_seconds": time.perf_counter() - started},
              "joint": joint, "conditional": conditional,
              "joint_conditional_oracle_spearman": finite(spearmanr(truth_joint, truth_cond).statistic)}
    arrays = {"joint_nll": -truth_joint, "conditional_nll": -truth_cond, "knn": knn, "behavior": behavior,
              **{"joint_" + k: v for k, v in joint_arrays.items()}, **{"conditional_" + k: v for k, v in cond_arrays.items()}}
    return record, arrays


def summarize(out):
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "cells").glob("*.json"))]
    flat = []
    for r in records:
        for target in ["joint", "conditional"]:
            item = r[target]
            for name, metrics in item["methods"].items():
                flat.append({**{k: r[k] for k in ["dim", "intrinsic", "family", "seed"]}, "target": target, "method": name,
                             **item["coordinate"], "rec_jaccard": item["rec_jaccard"], "dec_jaccard": item["dec_jaccard"],
                             "rank_spearman": item["method_rank_spearman"], "pair_order_agreement": item["pair_order_agreement"],
                             "top_method_agreement": int(item["top_method_agreement"]),
                             "estimated_matching_gate": int(item["estimated_matching_gate"]), **metrics})
    if flat:
        with (out / "per_seed.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(flat[0])); w.writeheader(); w.writerows(flat)
    groups = {}
    for row in flat:
        key = tuple(row[k] for k in ["dim", "intrinsic", "family", "target", "method"])
        groups.setdefault(key, []).append(row)
    result = []
    for key, rows in groups.items():
        item = dict(zip(["dim", "intrinsic", "family", "target", "method"], key)); item["seeds_completed"] = len(rows)
        for field in rows[0]:
            if field in item or field == "seed":
                continue
            values = np.array([r[field] for r in rows if r[field] is not None], dtype=float)
            if not len(values):
                item[field] = {"mean": None, "n": 0}; continue
            mean = float(values.mean()); se = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None
            radius = float(t.ppf(.975, len(values) - 1) * se) if se is not None else None
            item[field] = {"mean": mean, "n": len(values), "sd": float(values.std(ddof=1)) if len(values) > 1 else None,
                           "t95_lower": mean - radius if radius is not None else None,
                           "t95_upper": mean + radius if radius is not None else None}
        result.append(item)
    atomic_json(out / "summary.json", {"completed_cells": len(records), "seed_summary": result,
                                       "interval_scope": "t95 across independent data seeds, within each condition; no pooling dim8 duplicated controls"})


def self_test():
    # Check analytic density normalization, disconnected support, and the
    # conditional density p(a|s) = p(s,a) / p(s).
    for family in ["gaussian_mixture", "separated_slabs"]:
        s, a, z, _ = sample_distribution(5000, 32, "fixed8", family, 10)
        j, c = oracle_logdensities(z, a, family)
        assert np.isfinite(j).all() and np.isfinite(c).all()
        d, q = distribution_spec(32, "fixed8")
        assert d == 6 and np.allclose(q.T @ q, np.eye(6))
        assert np.allclose(s @ q, z, atol=2e-6)
        # Numerical integrate conditional action density at one fixed state.
        aa0 = np.linspace(-8, 8, 1501); aa1 = np.linspace(-6, 6, 801)
        grid0, grid1 = np.meshgrid(aa0, aa1, indexing="ij")
        grid = np.column_stack([grid0.ravel(), grid1.ravel()])
        zz = np.repeat(z[0:1], len(grid), axis=0)
        _, lc = oracle_logdensities(zz, grid, family)
        mass = np.exp(lc).sum() * (aa0[1] - aa0[0]) * (aa1[1] - aa1[0])
        assert abs(mass - 1) < .006, (family, mass)
    # A 21st cross-sample neighbor must not accidentally skip the closest query.
    fit = np.arange(50.)[:, None].astype(np.float32)
    query = np.array([[10.3], [20.7]], dtype=np.float32)
    value, _ = projected_knn(fit, query, workers=1)
    zf = (fit - fit.mean(0)) / (fit.std(0) + 1e-6)
    zq = (query - fit.mean(0)) / (fit.std(0) + 1e-6)
    expected = np.log1p(np.sort(np.abs(zq[:, None, 0] - zf[None, :, 0]), axis=1)[:, 20])
    assert np.allclose(value, expected)
    rng = np.random.default_rng(991)
    values = rng.integers(0, 9, 5000).astype(float)
    rec = rng.random(5000) < .2
    assert abs(top_budget(values).mean() - .12) < 1e-12
    assert abs(fixed_fir_phi(values, rec)[rec].mean() - .1) < 1e-12
    oracle = rng.normal(size=5000)
    clean = rng.normal(size=5000)
    world, _ = audit_world("identity", oracle, oracle, oracle, oracle, clean, np.zeros(5000), 13)
    assert world["rec_jaccard"] == 1 and world["dec_jaccard"] == 1
    for m in world["methods"].values():
        assert m["fir_budget12_error"] == m["recall_budget12_error"] == m["recall_fir10_error"] == 0
        assert abs(m["true_fir_of_estimated_fir10_rule"] - .1) < 1e-12
    # Full8 and fixed8 are identical controls, including samples and oracle.
    aa = sample_distribution(50, 8, "fixed8", "gaussian_mixture", 2)
    bb = sample_distribution(50, 8, "full", "gaussian_mixture", 2)
    assert all(np.array_equal(x, y) for x, y in zip(aa, bb))
    print(json.dumps({"self_test": "PASS", "checks": ["density normalization", "isometric reference measure", "heldout neighbor ordinal", "tie-neutral exact budgets", "identity audit errors", "dimension-8 equivalence"]}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument("--dims", nargs="+", type=int, default=[8, 32, 128])
    p.add_argument("--families", nargs="+", default=["gaussian_mixture", "separated_slabs"])
    p.add_argument("--intrinsics", nargs="+", default=["fixed8", "full"])
    p.add_argument("--seeds", nargs="+", type=int, default=[7101, 7102, 7103, 7104, 7105])
    p.add_argument("--n-fit", type=int, default=100000)
    p.add_argument("--n-eval", type=int, default=100000)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--save-arrays", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test(); return
    if args.out is None:
        p.error("--out is required")
    if min(args.n_fit, args.n_eval) < 1000 or min(args.threads, args.workers, args.epochs) < 1:
        p.error("Require >=1000 fit/eval rows and positive threads/workers/epochs")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        summarize(args.out); return
    current = protocol(args)
    path = args.out / "protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != current:
        raise RuntimeError("Experiment configuration differs; use a new output directory")
    atomic_json(path, current)
    atomic_json(args.out / "environment.json", {"python": platform.python_version(), "numpy": np.__version__,
                "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                "platform": platform.platform()})
    cells = list(itertools.product(args.dims, args.families, args.intrinsics, args.seeds))
    for dim, family, intrinsic, seed in cells:
        name = f"d{dim}_{family}_{intrinsic}_s{seed}"
        target = args.out / "cells" / (name + ".json")
        if target.exists():
            print("RESUME_SKIP", name, flush=True); continue
        print("START", name, flush=True)
        record, arrays = run_cell(args, dim, family, intrinsic, seed)
        atomic_json(target, record)
        if args.save_arrays:
            np.savez_compressed(target.with_suffix(".npz"), **{k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in arrays.items()})
        summarize(args.out)
        print("COMPLETE", name, "seconds", round(record["timing"]["wall_seconds"], 2), flush=True)
    atomic_json(args.out / "COMPLETE.json", {"expected": len(cells), "completed": len(list((args.out / "cells").glob("*.json")))})


if __name__ == "__main__":
    main()
