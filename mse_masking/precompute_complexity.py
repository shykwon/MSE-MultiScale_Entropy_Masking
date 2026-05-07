"""Pre-compute the multi-scale complexity map for an ETT dataset."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from complexity_utils import build_complexity_map


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "dataset" / "ETT-small"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "cache" / "complexity"

# ETT split convention from PatchTST/Informer: hour datasets 12/4/4 months,
# minute datasets the same in 15-min units (4x).
ETT_SPLITS = {
    "ETTh1": (12 * 30 * 24, 4 * 30 * 24, 4 * 30 * 24),
    "ETTh2": (12 * 30 * 24, 4 * 30 * 24, 4 * 30 * 24),
    "ETTm1": (12 * 30 * 24 * 4, 4 * 30 * 24 * 4, 4 * 30 * 24 * 4),
    "ETTm2": (12 * 30 * 24 * 4, 4 * 30 * 24 * 4, 4 * 30 * 24 * 4),
}


def load_ett(name: str, data_dir: Path) -> tuple[np.ndarray, list[str]]:
    df = pd.read_csv(data_dir / f"{name}.csv")
    cols = [c for c in df.columns if c != "date"]
    arr = df[cols].values.astype(np.float64)

    n_train, _, _ = ETT_SPLITS[name]
    scaler = StandardScaler()
    scaler.fit(arr[:n_train])
    return scaler.transform(arr), cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(ETT_SPLITS.keys()))
    ap.add_argument("--scales", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--m", type=int, default=2)
    ap.add_argument("--r_factor", type=float, default=0.2)
    ap.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--cache_dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = ap.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[load] {args.dataset} from {args.data_dir}")
    series, cols = load_ett(args.dataset, args.data_dir)
    print(f"[load] shape={series.shape} channels={cols}")

    print(f"[build] scales={args.scales} window={args.window} m={args.m} r={args.r_factor}")
    t0 = time.time()
    M = build_complexity_map(
        series,
        scales=tuple(args.scales),
        window=args.window,
        m=args.m,
        r_factor=args.r_factor,
    )
    dt = time.time() - t0
    print(f"[build] done in {dt:.1f}s, map shape={M.shape}, dtype={M.dtype}")
    print(
        f"[stats] min={M.min():.3f} max={M.max():.3f} mean={M.mean():.3f} "
        f"nan={int(np.isnan(M).sum())}"
    )

    out_npy = args.cache_dir / f"{args.dataset}_complexity.npy"
    out_meta = args.cache_dir / f"{args.dataset}_meta.json"
    np.save(out_npy, M)
    with open(out_meta, "w") as f:
        json.dump(
            {
                "dataset": args.dataset,
                "channels": cols,
                "scales": list(args.scales),
                "window": args.window,
                "m": args.m,
                "r_factor": args.r_factor,
                "shape": list(M.shape),
                "build_seconds": round(dt, 2),
            },
            f,
            indent=2,
        )
    print(f"[save] {out_npy}")
    print(f"[save] {out_meta}")


if __name__ == "__main__":
    main()
