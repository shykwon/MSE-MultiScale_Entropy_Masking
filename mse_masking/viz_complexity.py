"""Plot the cached complexity map: raw series, per-scale entropy, heatmap.

Example:
    python mse_masking/viz_complexity.py --dataset ETTh1 --channel 0 --out etth1_ch0.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "dataset" / "ETT-small"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "cache" / "complexity"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--length", type=int, default=2000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--cache_dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = ap.parse_args()

    M = np.load(args.cache_dir / f"{args.dataset}_complexity.npy")
    meta = json.loads((args.cache_dir / f"{args.dataset}_meta.json").read_text())
    scales = meta["scales"]
    df = pd.read_csv(args.data_dir / f"{args.dataset}.csv")
    cols = [c for c in df.columns if c != "date"]
    series = df[cols].values.astype(np.float64)

    s, l = args.start, args.length
    e = min(s + l, series.shape[0])
    raw = series[s:e, args.channel]
    comp = M[args.channel, :, s:e]

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(raw, color="black", lw=0.7)
    axes[0].set_title(f"{args.dataset} ch={cols[args.channel]} (raw, scaled)")
    axes[0].set_ylabel("value")

    for i, s_val in enumerate(scales):
        axes[1].plot(comp[i], lw=0.8, label=f"scale={s_val}")
    axes[1].set_title("Local SampEn per scale")
    axes[1].set_ylabel("entropy")
    axes[1].legend(loc="upper right", fontsize=8, ncol=len(scales))

    im = axes[2].imshow(
        comp,
        aspect="auto",
        origin="lower",
        cmap="viridis",
        extent=(0, comp.shape[1], -0.5, len(scales) - 0.5),
    )
    axes[2].set_yticks(range(len(scales)))
    axes[2].set_yticklabels([str(s) for s in scales])
    axes[2].set_ylabel("scale")
    axes[2].set_xlabel("time")
    fig.colorbar(im, ax=axes[2], orientation="vertical", fraction=0.04)
    axes[2].set_title("Complexity map (scale x time)")

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"[viz] saved {args.out}")
    print(
        f"[stats] map shape={M.shape} value range=({comp.min():.3f}, {comp.max():.3f}) "
        f"nan={int(np.isnan(comp).sum())}"
    )


if __name__ == "__main__":
    main()
