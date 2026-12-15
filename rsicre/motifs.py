"""Motif library used by the hidden oracle and exposed (as PWMs) to the harness.

The library is deliberately small: eight transcription-factor-like motifs, each
defined by an IUPAC consensus.  A position weight matrix (PWM) is derived from
the consensus by assigning most of the probability mass to the specified base(s)
and a small amount to the other bases.  Log-odds scores are computed against a
uniform background (0.25 per base).

The oracle uses a *hidden* grammar over a subset of these motifs (which motifs,
in which order, with which spacing).  The harness only sees the library, never
the grammar.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

IUPAC = {
    "A": "A",
    "C": "C",
    "G": "G",
    "T": "T",
    "R": "AG",
    "Y": "CT",
    "S": "CG",
    "W": "AT",
    "K": "GT",
    "M": "AC",
    "B": "CGT",
    "D": "AGT",
    "H": "ACT",
    "N": "ACGT",
}

BASES = "ACGT"


@dataclass(frozen=True)
class Motif:
    name: str
    consensus: str
    pwm: np.ndarray  # shape (4, len), log-odds
    max_llr: float

    @property
    def length(self) -> int:
        return self.pwm.shape[1]


def consensus_to_pwm(consensus: str, p_specific: float = 0.88) -> np.ndarray:
    """Turn an IUPAC consensus into a log-odds PWM."""
    n = len(consensus)
    pwm = np.zeros((4, n), dtype=np.float64)
    for j, ch in enumerate(consensus):
        allowed = IUPAC[ch]
        other = max(0.02, (1.0 - p_specific) / max(1, 4 - len(allowed)))
        for i, b in enumerate(BASES):
            p = (p_specific / len(allowed)) if b in allowed else other
            pwm[i, j] = np.log(p / 0.25)
    return pwm


_CONSENSUS: Dict[str, str] = {
    "M0": "WGATAR",
    "M1": "TTGCGCAA",
    "M2": "CAGCTG",
    "M3": "GGGAGGG",
    "M4": "TGACGTCA",
    "M5": "CTCTCTCT",
    "M6": "AACAAAG",
    "M7": "GTTAATNATTAC",
    "M8": "CACGTG",
    "M9": "AGGTCA",
    "M10": "GGAAGT",
    "M11": "TATAAAG",
}


def build_library() -> Dict[str, Motif]:
    lib: Dict[str, Motif] = {}
    for name, cons in _CONSENSUS.items():
        pwm = consensus_to_pwm(cons)
        lib[name] = Motif(name=name, consensus=cons, pwm=pwm, max_llr=float(pwm.clip(min=0).sum()))
    return lib


def encode(seq: str) -> np.ndarray:
    """One-hot encode a DNA string into shape (4, len)."""
    idx = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    out = np.zeros((4, len(seq)), dtype=np.float64)
    for i, b in enumerate(BASES.encode("ascii")):
        out[i, idx == b] = 1.0
    return out


def scan(seq: str, pwm: np.ndarray) -> np.ndarray:
    """Return the per-position log-odds score of a PWM along a sequence."""
    onehot = encode(seq)
    k = pwm.shape[1]
    n = onehot.shape[1] - k + 1
    if n <= 0:
        return np.zeros(0)
    # sliding window via cumulative trick on the elementwise product
    prod = pwm[:, None, :] * onehot[:, :, None]  # (4, L, k)
    # sum over bases and over kernel offset
    scores = np.zeros(n)
    for t in range(k):
        scores += prod[:, t : t + n, t].sum(axis=0)
    return scores


def motif_hits(seq: str, motif: Motif, threshold: float = 0.55) -> List[tuple]:
    """Return [(position, normalised_match)] with match >= threshold.

    Normalisation maps log-odds to [0, 1] using the maximum possible score of
    the motif, and applies a soft threshold so that near-consensus sites are
    close to 1.
    """
    raw = scan(seq, motif.pwm)
    if raw.size == 0 or motif.max_llr <= 0:
        return []
    norm = raw / motif.max_llr
    hits = [(int(p), float(v)) for p, v in enumerate(norm) if v >= threshold]
    return hits


def as_dict(lib: Dict[str, Motif]) -> Dict[str, dict]:
    return {
        name: {"consensus": m.consensus, "length": m.length, "pwm": m.pwm.tolist(), "max_llr": m.max_llr}
        for name, m in lib.items()
    }