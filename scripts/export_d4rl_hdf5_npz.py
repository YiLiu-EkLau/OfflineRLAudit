import argparse
from pathlib import Path

import h5py
import numpy as np


REQUIRED_KEYS = (
    "observations",
    "actions",
    "rewards",
    "next_observations",
    "terminals",
    "timeouts",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-n", type=int, default=None)
    args = parser.parse_args()

    with h5py.File(args.hdf5, "r") as source:
        missing = [key for key in REQUIRED_KEYS if key not in source]
        if missing:
            raise SystemExit(f"missing required HDF5 arrays: {missing}")
        n = len(source["observations"])
        if args.max_n is not None:
            n = min(n, args.max_n)
        payload = {
            key: np.asarray(source[key][:n])
            for key in REQUIRED_KEYS
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload)
    print(f"wrote {args.out}")
    print({key: value.shape for key, value in payload.items()})


if __name__ == "__main__":
    main()
