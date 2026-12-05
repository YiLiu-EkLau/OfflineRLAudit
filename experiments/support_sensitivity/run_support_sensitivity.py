"""One-factor sensitivity of the frozen support coordinate and candidate pools.

Compare neighbor counts, projection dimensions, and projection seeds.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

VARIANTS = (
    ("baseline", 20, 8, 0),
    ("k10", 10, 8, 0),
    ("k40", 40, 8, 0),
    ("dim4", 20, 4, 0),
    ("dim12", 20, 12, 0),
    ("projseed1", 20, 8, 1),
    ("projseed2", 20, 8, 2),
)
TASKS = ("hopper", "halfcheetah", "walker2d")
SCOPE = (
    "Support-coordinate and candidate-pool sensitivity on the selected datasets. "
    "Timings cover support scoring."
)


def load_reference(repo_root=None):
    """Load shared support functions without importing training dependencies."""
    roots = [Path(repo_root)] if repo_root else [Path.cwd(), *Path(__file__).resolve().parents]
    source = None
    for root in roots:
        for relative in ("score_iql_bench/_metrics.py", "code/frozen_support_audit/_metrics.py"):
            candidate = root / relative
            if candidate.is_file():
                source = candidate.resolve()
                break
        if source is not None:
            break
    if source is None:
        raise FileNotFoundError("Cannot locate _metrics.py; pass --repo-root containing score_iql_bench")
    spec = importlib.util.spec_from_file_location("supplement_metrics", source)
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    return metrics.robust_scale, metrics.knn_support_score, {
        "path": str(source),
        "loading": "Shared NumPy/SciPy support functions",
    }


def support_coordinate(features, robust_scale, k=20, projection_dim=8, projection_seed=0, workers=8):
    """Mirror the reference tree branch, exposing projection seed and workers."""
    if features.ndim != 2 or len(features) < 3 or features.shape[1] < 1:
        raise ValueError("Require a two-dimensional feature matrix with >=3 rows")
    if k < 1 or projection_dim < 1 or workers == 0 or workers < -1:
        raise ValueError("Require positive k/dimension and workers=-1 or workers>=1")
    if not np.isfinite(features).all():
        raise ValueError("Non-finite clean features")
    started = time.perf_counter()
    x = features.astype(np.float32)
    x = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-6)
    standardized = time.perf_counter()
    n = len(x)
    effective_k = min(max(1, k), n - 2)
    if x.shape[1] > projection_dim:
        rng = np.random.default_rng(projection_seed)
        projection = rng.normal(size=(x.shape[1], projection_dim)).astype(np.float32)
        projection, _ = np.linalg.qr(projection)
        x_query = (x @ projection[:, :projection_dim]).astype(np.float32)
    else:
        x_query = x
    projected = time.perf_counter()
    tree = cKDTree(x_query)
    built = time.perf_counter()
    distances, _ = tree.query(x_query, k=min(effective_k + 2, n), workers=workers)
    kth = distances[:, min(effective_k + 1, distances.shape[1] - 1)].astype(np.float32)
    queried = time.perf_counter()
    log_distance = np.log1p(kth)
    scores = robust_scale(log_distance)
    finished = time.perf_counter()
    timings = {
        "wall_seconds": finished - started,
        "standardize_seconds": standardized - started,
        "projection_seconds": projected - standardized,
        "tree_build_seconds": built - projected,
        "tree_query_seconds": queried - built,
        "log_and_scale_seconds": finished - queried,
        "effective_k": effective_k,
        "nonself_neighbor_ordinal": effective_k + 1,
        "effective_projection_dim": int(x_query.shape[1]),
        "projection_applied": bool(x.shape[1] > projection_dim),
    }
    return scores, log_distance, timings


def tie_diagnostics(raw, scores):
    """Count new boundary ties separately from pre-existing distance ties."""
    raw = np.asarray(raw, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    _, raw_counts = np.unique(raw, return_counts=True)
    _, score_counts = np.unique(scores, return_counts=True)
    report = {
        "raw_unique_values": int(len(raw_counts)),
        "raw_tied_rows": int(raw_counts[raw_counts > 1].sum()),
        "support_unique_values": int(len(score_counts)),
        "support_tied_rows": int(score_counts[score_counts > 1].sum()),
    }
    new_tied_pairs = 0
    for label, value in (("zero", 0.0), ("one", 1.0)):
        boundary_raw = raw[scores == value]
        _, counts = np.unique(boundary_raw, return_counts=True)
        count = len(boundary_raw)
        prior_pairs = sum(int(c) * (int(c) - 1) // 2 for c in counts)
        new_pairs = count * (count - 1) // 2 - prior_pairs
        report.update({
            f"clip_{label}_count": count,
            f"clip_{label}_fraction": count / len(raw),
            f"clip_{label}_distinct_raw_values": int(len(counts)),
            f"clip_{label}_new_tied_pairs": new_pairs,
        })
        new_tied_pairs += new_pairs
    report["clipping_new_tied_pairs"] = new_tied_pairs
    report["clipping_new_tied_pair_fraction"] = new_tied_pairs / (len(raw) * (len(raw) - 1) / 2)
    return report


def compare_candidates(scores, baseline):
    report = {}
    correlation = float(spearmanr(scores, baseline).statistic) if np.ptp(scores) and np.ptp(baseline) else float("nan")
    report["spearman_to_baseline"] = correlation if np.isfinite(correlation) else None
    for label, quantile in (("rare", 0.55), ("dense", 0.75)):
        threshold = float(np.quantile(scores, quantile))
        base_threshold = float(np.quantile(baseline, quantile))
        candidate = scores >= threshold if label == "rare" else scores <= threshold
        reference = baseline >= base_threshold if label == "rare" else baseline <= base_threshold
        intersection = int(np.count_nonzero(candidate & reference))
        union = int(np.count_nonzero(candidate | reference))
        entered = int(np.count_nonzero(candidate & ~reference))
        exited = int(np.count_nonzero(~candidate & reference))
        report.update({
            f"{label}_quantile": quantile,
            f"{label}_threshold": threshold,
            f"{label}_threshold_tied_rows": int(np.count_nonzero(scores == threshold)),
            f"{label}_candidate_count": int(candidate.sum()),
            f"{label}_baseline_candidate_count": int(reference.sum()),
            f"{label}_jaccard": intersection / union if union else 1.0,
            f"{label}_flip_count": entered + exited,
            f"{label}_flip_rate": (entered + exited) / len(scores),
            f"{label}_entered_count": entered,
            f"{label}_exited_count": exited,
        })
    return report


def verify_reference(features, scale, reference, workers, sample_n=512):
    """Force the original tree branch even when using a small validation sample."""
    sample = features[:min(len(features), sample_n)]
    observed, _, _ = support_coordinate(sample, scale, workers=workers)
    started = time.perf_counter()
    expected = reference(sample, k=20, exact_max_n=0, projection_dim=8)
    elapsed = time.perf_counter() - started
    matches = bool(np.allclose(observed, expected, rtol=1e-6, atol=1e-7))
    report = {
        "n": len(sample), "scope": "prefix sample, tree branch forced in original",
        "allclose": matches, "rtol": 1e-6, "atol": 1e-7,
        "max_abs_difference": float(np.max(np.abs(observed - expected))),
        "original_workers": -1, "original_wall_seconds": elapsed,
    }
    if not matches:
        raise AssertionError(f"Baseline differs from original knn_support_score: {report}")
    return report


def system_metadata():
    affinity = None
    affinity_source = None
    if hasattr(os, "sched_getaffinity"):
        affinity = sorted(os.sched_getaffinity(0))
        affinity_source = "os.sched_getaffinity"
    else:
        try:
            import psutil
            affinity = psutil.Process().cpu_affinity()
            affinity_source = "psutil.Process.cpu_affinity"
        except (ImportError, AttributeError, OSError):
            pass
    cpu_model = platform.processor()
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    versions = {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__}
    try:
        versions["torch_installed"] = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        versions["torch_installed"] = None
    try:
        from threadpoolctl import threadpool_info
        pools = threadpool_info()
    except ImportError:
        pools = None
    settings = {name: os.environ.get(name) for name in (
        "OMP_NUM_THREADS", "OMP_DYNAMIC", "OMP_PROC_BIND", "OMP_PLACES",
        "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "CUDA_VISIBLE_DEVICES",
    )}
    return {"platform": platform.platform(), "machine": platform.machine(),
            "hostname": platform.node(), "cpu_model": cpu_model,
            "logical_cpu_count": os.cpu_count(), "cpu_affinity": affinity,
            "cpu_affinity_source": affinity_source, "versions": versions,
            "thread_environment": settings, "threadpools": pools,
            "compute_device": "CPU; cKDTree and NumPy, GPU is not used"}


def write_results(out_dir, document):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "support_sensitivity.json"
    temp_path = json_path.with_suffix(".json.tmp")
    temp_path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp_path.replace(json_path)
    rows = document["rows"]
    if rows:
        csv_path = out_dir / "support_sensitivity.csv"
        temp_csv = csv_path.with_suffix(".csv.tmp")
        with temp_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temp_csv.replace(csv_path)


def run_task(path, task, scale, reference, workers, expected_n, reference_check_n,
             verify_full_baseline, rows, on_progress):
    started = time.perf_counter()
    with np.load(path, allow_pickle=False) as dataset:
        observations = np.asarray(dataset["observations"], dtype=np.float32)
        actions = np.asarray(dataset["actions"], dtype=np.float32)
    if observations.ndim != 2 or actions.ndim != 2 or len(observations) != len(actions):
        raise ValueError(f"Unaligned observations/actions in {path}")
    if len(observations) != expected_n:
        raise ValueError(f"Expected exactly {expected_n} rows, got {len(observations)} in {path}")
    features = np.concatenate([observations, actions], axis=1)
    dataset_meta = {"task": task, "path": str(path.resolve()),
                    "bytes": path.stat().st_size, "n": len(features),
                    "state_dim": observations.shape[1], "action_dim": actions.shape[1],
                    "load_seconds": time.perf_counter() - started,
                    "features": "concatenated clean observations and actions",
                    "reference_check": verify_reference(features, scale, reference, workers, reference_check_n),
                    "full_data_reference_check": {"performed": False}}
    baseline = None
    for variant, k, dim, seed in VARIANTS:
        scores, raw, timing = support_coordinate(features, scale, k, dim, seed, workers)
        if baseline is None:
            baseline = scores.copy()
            if verify_full_baseline:
                started = time.perf_counter()
                expected = reference(features, k=20, exact_max_n=0, projection_dim=8)
                elapsed = time.perf_counter() - started
                ok = bool(np.allclose(scores, expected, rtol=1e-6, atol=1e-7))
                dataset_meta["full_data_reference_check"] = {
                    "performed": True, "allclose": ok,
                    "max_abs_difference": float(np.max(np.abs(scores - expected))),
                    "rtol": 1e-6, "atol": 1e-7, "original_workers": -1,
                    "original_wall_seconds": elapsed,
                }
                if not ok:
                    raise AssertionError("Full-data baseline differs from original scorer")
        row = {"task": task, "variant": variant, "n": len(features), "k": k,
               "projection_dim": dim, "projection_seed": seed, "workers": workers,
               **timing,
               **compare_candidates(scores, baseline), **tie_diagnostics(raw, scores)}
        rows.append(row)
        on_progress(dataset_meta, row)
    return dataset_meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=list(TASKS))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--expected-n", type=int, default=100000,
                        help="Required row count; use smaller values for test datasets")
    parser.add_argument("--reference-check-n", type=int, default=512)
    parser.add_argument("--verify-full-baseline", action="store_true",
                        help="Also rerun the original scorer on all rows (workers=-1)")
    args = parser.parse_args(argv)
    if args.workers == 0 or args.workers < -1 or args.expected_n < 3 or args.reference_check_n < 3:
        parser.error("workers must be -1 or positive; row counts must be >=3")
    scale, reference, reference_meta = load_reference(args.repo_root)
    document = {
        "schema": "support_coordinate_sensitivity_v1", "status": "running",
        "created_utc": datetime.now(timezone.utc).isoformat(), "scope": SCOPE,
        "reference_source": reference_meta,
        "invocation": vars(args).copy(), "system": system_metadata(),
        "protocol": {"one_factor_at_a_time": True, "variants": VARIANTS,
                     "neighbor_convention": "zero-based k after excluding self; k20 means 21st nonself",
                     "normalization": "reference float32 coordinate mean/std + 1e-6",
                     "projection": "float32 Gaussian matrix, NumPy QR, then float32 projection",
                     "scaling": "original robust_scale(log1p(kth_distance)); median/MAD then 1/99 percentile clipping",
                     "rare_candidates": "score >= quantile(score, 0.55)",
                     "dense_candidates": "score <= quantile(score, 0.75); candidate pools overlap",
                     "flip_rate": "symmetric difference of variant and baseline membership divided by all N rows",
                     "tie_pairs": "new unordered equal-score pairs at 0 or 1, subtracting pre-existing raw ties",
                     "timing": "one run per variant, normalization through robust_scale; validation, input checks, metrics and I/O excluded",
                     "timing_order": "fixed VARIANTS order; exploratory timings, no repeated benchmark",
                     "sample_type": "100k official prefix" if args.expected_n == 100000 else "non-100k smoke test"},
        "datasets": {}, "rows": [],
    }
    document["invocation"] = {key: str(value) if isinstance(value, Path) else value
                              for key, value in document["invocation"].items()}
    for task in dict.fromkeys(args.tasks):
        path = args.data_dir / f"{task}_medium-v2_official_100k.npz"
        def on_progress(dataset_meta, row):
            document["datasets"][task] = dataset_meta
            write_results(args.out_dir, document)
            print(json.dumps({"task": task, "variant": row["variant"],
                              "wall_seconds": row["wall_seconds"],
                              "spearman_to_baseline": row["spearman_to_baseline"]}), flush=True)
        run_task(path, task, scale, reference, args.workers, args.expected_n,
                 args.reference_check_n, args.verify_full_baseline, document["rows"], on_progress)
    document["status"] = "complete"
    document["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_results(args.out_dir, document)
    print(f"Saved {args.out_dir / 'support_sensitivity.json'} and support_sensitivity.csv", flush=True)
    return document


if __name__ == "__main__":
    main()
