"""Download public D4RL datasets using the official dataset URL mapping."""

from __future__ import annotations

import argparse
from pathlib import Path
import runpy
import urllib.request


DATASETS = (
    "hopper-medium-v2", "halfcheetah-medium-v2", "walker2d-medium-v2",
    "walker2d-medium-replay-v2", "maze2d-umaze-v1", "maze2d-umaze-dense-v1",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d4rl-root", type=Path, default=Path("third_party/D4RL"))
    parser.add_argument("--out", type=Path, default=Path("data_full"))
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    args = parser.parse_args()
    mapping = args.d4rl_root / "d4rl" / "infos.py"
    if not mapping.is_file():
        parser.error("Clone D4RL first; see docs/DATASETS.md, or set --d4rl-root.")
    urls = runpy.run_path(str(mapping))["DATASET_URLS"]
    unknown = set(args.datasets) - urls.keys()
    if unknown:
        parser.error("Unknown dataset IDs: " + ", ".join(sorted(unknown)))
    args.out.mkdir(parents=True, exist_ok=True)
    for task in args.datasets:
        destination = args.out / (task + ".hdf5")
        if destination.exists():
            print("Using", destination)
            continue
        temporary = destination.with_suffix(".hdf5.part")
        print("Downloading", task, flush=True)
        urllib.request.urlretrieve(urls[task], temporary)
        temporary.replace(destination)
        print("Saved", destination)


if __name__ == "__main__":
    main()
