"""Sequence utilities available to candidate harnesses.

This module is the *only* library the sandboxed harness may import besides the
Python standard library and numpy.  It deliberately contains no fitness
function: every evaluation must go through `ctx.evaluate`, which is metered.
"""

from __future__ import annotations

import random
from typing import Dict, List

import numpy as np

BASES = "ACGT"
_COMP = str.maketrans("ACGT", "TGCA")


def random_seq(n: int, rng: random.Random, gc: float | None = None) -> str:
    if gc is None:
        return "".join(rng.choice(BASES) for _ in range(n))
    out = []
    for _ in range(n):
        if rng.random() < gc:
            out.append(rng.choice("GC"))
        else:
            out.append(rng.choice("AT"))
    return "".join(out)


def gc_content(seq: str) -> float:
    return sum(seq.count(b) for b in "GC") / max(1, len(seq))


def revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def mutate(seq: str, rng: random.Random, n_subs: int = 1) -> str:
    s = list(seq)
    for _ in range(n_subs):
        i = rng.randrange(len(s))
        s[i] = rng.choice([b for b in BASES if b != s[i]])
    return "".join(s)


def hamming(a: str, b: str) -> int:
    return sum(1 for x, y in zip(a, b) if x != y)


def repair_gc(seq: str, target: float, rng: random.Random, tolerance: float = 0.02) -> str:
    """Greedily flip bases until GC content is within `tolerance` of target."""
    s = list(seq)
    for _ in range(4 * len(s)):
        gc = gc_content("".join(s))
        if abs(gc - target) <= tolerance:
            break
        need_more = gc < target
        idx = [i for i, b in enumerate(s) if (b in "AT") == need_more]
        if not idx:
            break
        i = rng.choice(idx)
        s[i] = rng.choice("GC" if need_more else "AT")
    return "".join(s)


def find_sites(seq: str, pwm: np.ndarray, threshold: float = 0.55) -> List[tuple]:
    """Scan a PWM (4 x k log-odds) and return [(pos, normalised_score)]."""
    pwm = np.asarray(pwm, dtype=float)
    k = pwm.shape[1]
    max_llr = float(pwm.clip(min=0).sum())
    if max_llr <= 0:
        return []
    out = []
    for i in range(len(seq) - k + 1):
        window = seq[i : i + k]
        llr = 0.0
        ok = True
        for j, ch in enumerate(window):
            b = BASES.find(ch)
            if b < 0:
                ok = False
                break
            llr += pwm[b, j]
        if ok and llr / max_llr >= threshold:
            out.append((i, llr / max_llr))
    return out


_IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "A", "Y": "C", "S": "G", "W": "A",
    "K": "G", "M": "A", "B": "C", "D": "A",
    "H": "A", "N": "A",
}


def motif_seq(consensus: str) -> str:
    """Concrete representative of an IUPAC consensus (first allowed base)."""
    return "".join(_IUPAC.get(ch, "A") for ch in consensus)


def insert_motif(seq: str, consensus: str, pos: int) -> str:
    """Overwrite `seq` at `pos` (in place semantics) with the motif."""
    concrete = motif_seq(consensus)
    return seq[:pos] + concrete + seq[pos + len(concrete) :]


def consensus_of(motif_entry: Dict) -> str:
    return motif_entry["consensus"]