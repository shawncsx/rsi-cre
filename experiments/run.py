"""Command-line entry point for one RSI run.

Examples
--------
    python -m experiments.run --condition rsi --seed 0 --gens 15
    python -m experiments.run --condition seed --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rsicre.loop import run_loop  # noqa: E402
from rsicre.proposer import get_proposer  # noqa: E402

SEED_PATH = os.path.join(ROOT, "harnesses", "seed.py")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="rsi",
                    choices=["rsi", "numeric", "noarchive", "noval", "restart", "seed"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gens", type=int, default=15)
    ap.add_argument("--budget", type=int, default=128)
    ap.add_argument("--backend", default="ollama")
    ap.add_argument("--model", default="Qwen3.5:4B")
    ap.add_argument("--base-url", default=os.environ.get("RSI_BASE_URL"))
    ap.add_argument("--api-key", default=os.environ.get("RSI_API_KEY"))
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--temperature", type=float, default=0.35)
    ap.add_argument("--margin", type=float, default=0.015)
    ap.add_argument("--candidates", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    with open(SEED_PATH, encoding="utf-8") as f:
        seed_source = f.read()

    out_dir = args.out or os.path.join(ROOT, "runs", args.condition, f"seed{args.seed}")
    os.makedirs(out_dir, exist_ok=True)

    if args.condition == "seed":
        from rsicre.loop import TEST_ENVS, VAL_ENVS, evaluate_source

        cache = {}
        val = evaluate_source(seed_source, VAL_ENVS, args.budget, cache=cache)
        test = evaluate_source(seed_source, TEST_ENVS, args.budget, cache=cache)
        probe = evaluate_source(seed_source, TEST_ENVS, 32, cache=cache)
        summary = {"condition": "seed", "seed_val": val["mean"], "test_seed": test["mean"],
                   "test_best": test["mean"], "probe32_seed": probe["mean"],
                   "probe32_best": probe["mean"], "best_val": val["mean"], "best_gen": 0,
                   "n_accepted": 0, "n_failed": 0, "loc_best": len(seed_source.splitlines())}
        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(json.dumps(summary, indent=2))
        return

    proposer = get_proposer(args.backend, model=args.model, temperature=args.temperature,
                            base_url=args.base_url, api_key=args.api_key,
                            max_tokens=args.max_tokens)
    print(f"[proposer] backend={args.backend} model={args.model}", flush=True)
    summary = run_loop(
        seed_source=seed_source,
        proposer=proposer,
        condition=args.condition,
        generations=args.gens,
        budget=args.budget,
        out_dir=out_dir,
        llm_seed=args.seed,
        numeric_only=(args.condition == "numeric"),
        select_on=("train" if args.condition == "noval" else "val"),
        margin=args.margin,
        n_candidates=args.candidates,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
