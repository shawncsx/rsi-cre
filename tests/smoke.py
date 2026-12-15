"""Smoke test: oracle calibration and seed-harness execution (no LLM needed)."""

import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsicre.motifs import build_library  # noqa: E402
from rsicre.oracle import LENGTH, Oracle  # noqa: E402
from rsicre.sandbox import run_episode  # noqa: E402

IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T", "R": "A", "Y": "C", "S": "G",
         "W": "A", "K": "G", "M": "A", "B": "C", "D": "A", "H": "A", "N": "A"}


def concrete(cons: str) -> str:
    return "".join(IUPAC[c] for c in cons)


def main() -> None:
    lib = build_library()
    oracle = Oracle(2)
    rng = random.Random(0)
    rand = "".join(rng.choice("ACGT") for _ in range(LENGTH))
    print("random   :", {k: round(v, 3) for k, v in oracle.score(rand).items()})
    print("grammar  :", oracle.grammar.to_json())

    seq = list(rand)
    pos = 20
    for name, gap in zip(oracle.grammar.target, [0] + oracle.grammar.gaps):
        pos += int(gap)
        motif = concrete(lib[name].consensus)
        seq[pos:pos + len(motif)] = list(motif)
        pos += len(motif)
    print("designed :", {k: round(v, 3) for k, v in oracle.score("".join(seq)).items()})

    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "harnesses", "seed.py"), encoding="utf-8") as f:
        src = f.read()
    result = run_episode(src, env_id=2, seed=2002, budget=512, timeout=180)
    print(f"seed harness: ok={result.ok} fitness={result.fitness:.3f} target={result.target:.3f} "
          f"off={result.offtarget:.3f} pen={result.penalty:.3f} n_eval={result.n_eval} "
          f"{result.seconds:.1f}s err={result.error[:400]}")


if __name__ == "__main__":
    main()