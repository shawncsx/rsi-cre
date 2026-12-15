"""Run the full experiment grid, resuming where a summary already exists.

    python -m experiments.run_all --gens 15 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=15)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--conditions", nargs="+",
                    default=["rsi", "numeric", "noarchive", "noval", "restart"])
    ap.add_argument("--budget", type=int, default=128)
    ap.add_argument("--model", default="Qwen3.5:4B")
    ap.add_argument("--margin", type=float, default=0.015)
    args = ap.parse_args()

    grid = [(c, s) for c in args.conditions for s in args.seeds]
    if "seed" not in args.conditions:
        grid.append(("seed", 0))

    for condition, seed in grid:
        out_dir = os.path.join(ROOT, "runs", condition, f"seed{seed}")
        summary_path = os.path.join(out_dir, "summary.json")
        if os.path.exists(summary_path):
            print(f"[skip] {condition} seed={seed} (summary exists)")
            continue
        cmd = [sys.executable, "-m", "experiments.run", "--condition", condition,
               "--seed", str(seed), "--gens", str(args.gens), "--budget", str(args.budget),
               "--model", args.model, "--margin", str(args.margin)]
        print(f"[run ] {condition} seed={seed}", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=ROOT)
        print(f"[done] {condition} seed={seed} in {time.time()-t0:.0f}s rc={proc.returncode}", flush=True)
        time.sleep(1)

    print("all done")


if __name__ == "__main__":
    main()