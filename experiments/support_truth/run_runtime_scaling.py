"""Isolated CPU-limited end-to-end and cached audit timings.

Run only when other workloads are idle. Each mode runs in a fresh process.
Requires score_iql_bench and an NPZ/HDF5 dataset with enough rows for the requested sizes.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time

VERSION = "runtime-scaling-v1"


def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def configure_cpu(count):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
        os.environ[name] = str(count)
    if hasattr(os, "sched_getaffinity"):
        allowed = sorted(os.sched_getaffinity(0))
        if len(allowed) < count:
            raise RuntimeError(f"Requested {count} CPUs but affinity allows {len(allowed)}")
        os.sched_setaffinity(0, allowed[:count])


def resource_metadata():
    result = {"python": platform.python_version(), "platform": platform.platform(),
              "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}
    for name, path in [("cpu_max", "/sys/fs/cgroup/cpu.max"), ("memory_max", "/sys/fs/cgroup/memory.max")]:
        if Path(path).exists():
            result[name] = Path(path).read_text().strip()
    return result


def support_score(features, workers):
    import numpy as np
    from scipy.spatial import cKDTree
    from score_iql_bench.detectors import robust_scale
    x = features.astype(np.float32)
    x = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-6)
    if x.shape[1] > 8:
        projection = np.random.default_rng(0).normal(size=(x.shape[1], 8)).astype(np.float32)
        projection, _ = np.linalg.qr(projection)
        x = (x @ projection).astype(np.float32)
    tree = cKDTree(x)
    # k=20 in the original tree means the 21st non-self neighbor.
    distances, _ = tree.query(x, k=[22], workers=workers)
    return robust_scale(np.log1p(distances[:, 0].astype(np.float32)))


class PeakRSS:
    def __enter__(self):
        import psutil
        self.proc = psutil.Process()
        self.stop = threading.Event()
        self.peak = self.proc.memory_info().rss
        def sample():
            while not self.stop.wait(.01):
                self.peak = max(self.peak, self.proc.memory_info().rss)
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self
    def __exit__(self, *exc):
        self.peak = max(self.peak, self.proc.memory_info().rss)
        self.stop.set(); self.thread.join()


def prep(args):
    import numpy as np
    sys.path.insert(0, str(args.repo))
    from score_iql_bench.npz_corruption import make_support_corruption
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if args.source.suffix.lower() in [".hdf5", ".h5"]:
        import h5py
        opened = h5py.File(args.source, "r")
    else:
        opened = np.load(args.source, allow_pickle=False)
    with opened as source:
        count = len(source["observations"])
        if count < max(args.sizes):
            raise RuntimeError(f"Source has {count} rows; requested {max(args.sizes)}. No duplication or silent downsampling allowed.")
        order = np.random.default_rng(8401).permutation(count)
        # Reward scoring and this corruption utility need only observed (s,a,r).
        # Keep a raw HDF5's final valid row; do not invent its missing successor.
        full = {key: np.asarray(source[key]) for key in ["observations", "actions", "rewards"]}
    source_load_seconds = time.perf_counter() - started
    for n in args.sizes:
        fixture = args.out / "fixtures" / f"n{n}.npz"
        meta = fixture.with_suffix(".json")
        if fixture.exists() and meta.exists():
            old = json.loads(meta.read_text())
            expected = {"n": n, "source": str(args.source.resolve()),
                        "source_rows": count, "subset_seed": 8401}
            if any(old.get(key) != value for key, value in expected.items()):
                raise RuntimeError("Existing fixture has a different data configuration")
            continue
        start = time.perf_counter()
        selected = order[:n]
        clean = {key: value[selected] for key, value in full.items()}
        features = np.concatenate([clean["observations"], clean["actions"]], axis=1).astype(np.float32)
        support = support_score(features, max(args.cpus))
        corrupted, labels = make_support_corruption(clean, rare_frac=.08, dense_corrupt_frac=.12,
            rare_support_q=.55, dense_support_q=.75, support_k=20, support_feature_mode="state_action",
            action_corruption="none", reward_corruption="symmetric_shift", reward_boost=.1, reward_noise=.05,
            corruption_selection="dense_support", seed=8402, placement_seed=8402, perturbation_seed=8403,
            precomputed_support=support)
        fixture.parent.mkdir(parents=True, exist_ok=True)
        np.savez(fixture, features=features, rewards=corrupted["rewards"], is_rare=labels.is_rare,
                 is_corrupt=labels.is_corrupt, is_dense=labels.is_dense, support_reference=support)
        write_json(meta, {"n": n, "source": str(args.source.resolve()), "source_rows": count,
                         "subset_seed": 8401,
                         "source_load_seconds": source_load_seconds, "prepare_seconds": time.perf_counter() - start,
                         "note": "Common controlled-benchmark fixture preparation, outside measured scoring pipelines; prefix of one random permutation gives nested nonduplicated subsets. Reward-score audit consumes observed (s,a,r) rows."})
        print("FIXTURE", n, flush=True)


def worker(args):
    configure_cpu(args.worker_cpus)
    import numpy as np
    import scipy
    import torch
    sys.path.insert(0, str(args.repo))
    from score_iql_bench.detectors import (_binary_auc, conditional_z_score, crossfit_reward_residual,
        detector_report, matching_balance_report)
    torch.set_num_threads(args.worker_cpus)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.device.startswith("cuda"):
        warm = torch.randn(128, 128, device=args.device)
        for _ in range(10):
            warm @ warm
        torch.cuda.synchronize()
        del warm
        torch.cuda.reset_peak_memory_stats()
    stages = {}
    def timed(name, fn):
        if args.device.startswith("cuda"): torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        if args.device.startswith("cuda"): torch.cuda.synchronize()
        stages[name] = time.perf_counter() - start
        return result
    mode = args.worker_mode
    cached = args.worker_cached
    fixture = args.out / "fixtures" / f"n{args.worker_n}.npz"
    stem = f"n{args.worker_n}_cpu{args.worker_cpus}_r{args.worker_repeat}_{mode}"
    cache_path = args.out / "cache" / (stem + ".npz")
    with PeakRSS() as monitor:
        start_all = time.perf_counter()
        if cached:
            if not cache_path.exists():
                raise RuntimeError("Cache must be generated by the corresponding uncached worker")
            def load_cache():
                with np.load(cache_path) as z:
                    return {key: z[key] for key in z.files}
            values = timed("io_load", load_cache)
            score = values["score"]
            rare, corrupt, dense = values["is_rare"], values["is_corrupt"], values["is_dense"]
            support = values.get("support")
            features = None
        else:
            def load_fixture():
                with np.load(fixture) as z:
                    return {key: z[key] for key in ["features", "rewards", "is_rare", "is_corrupt", "is_dense"]}
            values = timed("io_load", load_fixture)
            features = values["features"]
            rare, corrupt, dense = values["is_rare"], values["is_corrupt"], values["is_dense"]
            residual = timed("score_fit", lambda: crossfit_reward_residual(features, values["rewards"], folds=3,
                epochs=args.epochs, seed=8500 + args.worker_repeat, device=args.device))
            if mode == "raw_pooled":
                score, support = residual, None
            else:
                support = timed("support_fit", lambda: support_score(features, args.worker_cpus))
                score = timed("calibration", lambda: conditional_z_score(residual, support, bins=10))
        if mode == "audit":
            # Full report includes its own pooled AUC, so do not compute it twice.
            result = timed("full_audit_metrics", lambda: detector_report({"conditional": score}, rare, corrupt, dense,
                support_score=support, support_match_mode="caliper", support_match_caliper=.0025))
            pooled = result["conditional"]["corruption_auc"]
            balance = timed("matching_balance", lambda: matching_balance_report(support, rare & ~corrupt,
                dense & corrupt, caliper=.0025, covariates=None))
            matched = int(balance["matched_pair_n"])
        else:
            pooled = timed("pooled_auc", lambda: _binary_auc(score, corrupt))
            matched = None
        measured_total = time.perf_counter() - start_all
    output = {"version": VERSION, "n": args.worker_n, "cpus": args.worker_cpus, "repeat": args.worker_repeat,
              "mode": mode, "cached": cached, "stages_seconds": stages,
              "wall_including_io_seconds": measured_total, "wall_excluding_io_seconds": measured_total - stages["io_load"],
              "peak_rss_sampled_bytes": monitor.peak, "pooled_auc": float(pooled), "matched_n": matched,
              "environment": {**resource_metadata(), "numpy": np.__version__,
                  "scipy": scipy.__version__, "torch": torch.__version__, "device": args.device,
                  "torch_threads": torch.get_num_threads(), "knn_workers": args.worker_cpus,
                  "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None},
              "scope": "Single dense-corruption batch. Uncached includes fit; cached loads complete support/score cache and performs metrics only. Process import and CUDA warmup excluded from timing; fixture generation and cache writes reported separately. OS page cache is not cleared."}
    try:
        import resource
        output["peak_rss_process_lifetime_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    except ImportError:
        output["peak_rss_process_lifetime_bytes"] = None
    if args.device.startswith("cuda"):
        output["peak_cuda_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
        output["peak_cuda_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
    if not cached:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        start_write = time.perf_counter()
        payload = {"score": score, "is_rare": rare, "is_corrupt": corrupt, "is_dense": dense}
        if support is not None: payload["support"] = support
        np.savez(cache_path, **payload)
        output["excluded_cache_write_seconds"] = time.perf_counter() - start_write
    destination = args.out / "measurements" / f"{stem}_{'cached' if cached else 'uncached'}.json"
    write_json(destination, output)
    print("MEASUREMENT", destination.name, round(measured_total, 3), flush=True)


def summarize(out):
    import numpy as np
    rows = [json.loads(p.read_text()) for p in sorted((out / "measurements").glob("*.json"))]
    groups = {}
    for r in rows:
        key = (r["n"], r["cpus"], r["mode"], r["cached"])
        groups.setdefault(key, []).append(r)
    report = []
    for key, values in groups.items():
        item = dict(zip(["n", "cpus", "mode", "cached"], key)); item["repeats"] = len(values)
        for metric in ["wall_including_io_seconds", "wall_excluding_io_seconds", "peak_rss_sampled_bytes", "peak_cuda_allocated_bytes"]:
            valid = [r[metric] for r in values if r.get(metric) is not None]
            if valid: item[metric] = {"median": float(np.median(valid)), "min": float(min(valid)), "max": float(max(valid))}
        report.append(item)
    write_json(out / "summary.json", {"measurements": len(rows), "groups": report})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2], help="Package root")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sizes", nargs="+", type=int, default=[100000, 300000, 1000000])
    p.add_argument("--cpus", nargs="+", type=int, default=[4, 8])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--worker-mode", choices=["raw_pooled", "same_score_pooled", "audit"])
    p.add_argument("--worker-n", type=int)
    p.add_argument("--worker-cpus", type=int)
    p.add_argument("--worker-repeat", type=int)
    p.add_argument("--worker-cached", action="store_true")
    args = p.parse_args()
    if args.worker_mode:
        worker(args); return
    if args.summarize_only:
        summarize(args.out); return
    if args.source is None:
        p.error("--source is required")
    args.out.mkdir(parents=True, exist_ok=True)
    current = {"version": VERSION, "source": str(args.source.resolve()),
               "sizes": args.sizes, "cpus": args.cpus, "repeats": args.repeats, "epochs": args.epochs, "device": args.device,
               "modes": ["raw_pooled", "same_score_pooled", "audit"],
               "cached_variants": [False, True], "execution": "fresh subprocess for every condition/mode/cache state",
               "isolation_requirement": "Run on an idle GPU and reserved CPUs; no concurrent training during timing",
               "cache_definition": "complete score/support cache, not merely support cache",
               "source_is_real_unique_rows": True}
    config_path = args.out / "protocol.json"
    if config_path.exists() and json.loads(config_path.read_text()) != current:
        raise RuntimeError("Experiment configuration differs; use a new output directory")
    write_json(config_path, current)
    configure_cpu(max(args.cpus))
    prep(args)
    if args.prepare_only: return
    modes = ["raw_pooled", "same_score_pooled", "audit"]
    for n in args.sizes:
        for cpu in args.cpus:
            for rep in range(args.repeats):
                # Rotate mode order to avoid consistent first-mode bias.
                order = modes[rep % 3:] + modes[:rep % 3]
                for mode in order:
                    for cached in [False, True]:
                        name = f"n{n}_cpu{cpu}_r{rep}_{mode}_{'cached' if cached else 'uncached'}.json"
                        path = args.out / "measurements" / name
                        if path.exists():
                            print("RESUME_SKIP", name, flush=True); continue
                        command = [sys.executable, str(Path(__file__).resolve()), "--repo", str(args.repo), "--out", str(args.out),
                                   "--device", args.device, "--epochs", str(args.epochs), "--worker-mode", mode,
                                   "--worker-n", str(n), "--worker-cpus", str(cpu), "--worker-repeat", str(rep)]
                        if cached: command.append("--worker-cached")
                        subprocess.run(command, check=True)
                        summarize(args.out)
    expected = len(args.sizes) * len(args.cpus) * args.repeats * 3 * 2
    write_json(args.out / "COMPLETE.json", {"expected": expected, "completed": len(list((args.out / "measurements").glob("*.json")))})


if __name__ == "__main__":
    main()
