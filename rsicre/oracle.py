"""The hidden oracle.

The oracle defines a *regulatory grammar*: a small set of transcription-factor
motifs that must appear in a particular order, separated by gaps drawn around a
preferred spacing, while a second (off-target) motif set must be avoided.  The
grammar parameters are sampled per *environment* and are never exposed to the
harness; the harness only receives scalar read-outs from `evaluate`.

Three read-outs are returned per sequence, mirroring a multi-channel reporter
assay:

    target     -- how well the target grammar is satisfied, in [0, 1]
    offtarget  -- how strongly the off-target grammar is satisfied, in [0, 1]
    penalty    -- violation of hard constraints (GC window, homopolymers,
                  low complexity, motif over-copying), in [0, 1]

and the scalar fitness

    fitness = clip(target * (1 - 0.55 * off_weight * offtarget) - 0.7 * penalty, 0, 1)

which rewards a sequence that implements the target program while avoiding the
off-target program, exactly like a cell-type-specificity objective in CRE design.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .motifs import BASES, Motif, build_library, motif_hits

LENGTH = 200


@dataclass
class Grammar:
    env_id: int
    target: List[str]
    weights: List[float]
    gaps: List[float]          # preferred gap between consecutive target motifs
    gap_sigma: List[float]
    offtarget: List[str]
    off_weight: float
    gc_opt: float

    def to_json(self) -> dict:
        return {
            "env_id": self.env_id,
            "target": self.target,
            "weights": self.weights,
            "gaps": self.gaps,
            "gap_sigma": self.gap_sigma,
            "offtarget": self.offtarget,
            "off_weight": self.off_weight,
            "gc_opt": self.gc_opt,
        }


def make_grammar(env_id: int, library: Dict[str, Motif]) -> Grammar:
    rng = np.random.default_rng(10_000 + env_id)
    names = sorted(library)
    perm = rng.permutation(len(names))
    target = [names[i] for i in perm[:4]]
    offtarget = [names[i] for i in perm[4:7]]
    weights = [float(w) for w in rng.uniform(0.6, 1.0, size=4)]
    gaps = [float(g) for g in rng.integers(4, 18, size=3)]
    sigmas = [float(s) for s in rng.uniform(3.5, 6.5, size=3)]
    off_weight = float(rng.uniform(0.8, 1.0))
    gc_opt = float(rng.uniform(0.40, 0.50))
    return Grammar(env_id, target, weights, gaps, sigmas, offtarget, off_weight, gc_opt)


def _spacing_bonus(gap: float, centre: float, sigma: float) -> float:
    return float(math.exp(-0.5 * ((gap - centre) / sigma) ** 2))


def _best_ordered_hits(seq: str, grammar: Grammar, library: Dict[str, Motif]) -> float:
    """Partial-credit target score.

    Each motif contributes the best match found anywhere in the sequence.  When
    two or more motifs are present, the score is multiplied by how well their
    best sites respect the required order and the preferred spacing, so that a
    sequence containing the right motifs in the wrong arrangement still scores
    above chance but clearly below a correct arrangement.
    """
    hits = [motif_hits(seq, library[m], threshold=0.45) for m in grammar.target]
    best = []
    for h in hits:
        if not h:
            best.append((None, 0.0))
        else:
            pos, val = max(h, key=lambda x: x[1])
            best.append((pos, val))

    total_w = sum(grammar.weights)
    quality = sum(w * v for w, (_, v) in zip(grammar.weights, best)) / total_w
    if quality <= 0:
        return 0.0

    present = [(i, p, v) for i, (p, v) in enumerate(best) if p is not None and v > 0.45]
    k = len(present)
    presence_mult = 0.15 + 0.2125 * k
    if k < 2:
        return quality * presence_mult * 0.45

    ordered, spacing = [], []
    for (i, p_i, _), (j, p_j, _) in zip(present, present[1:]):
        if j != i + 1:
            continue
        ordered.append(1.0 if p_i + library[grammar.target[i]].length <= p_j else 0.0)
        gap = p_j - (p_i + library[grammar.target[i]].length)
        spacing.append(_spacing_bonus(gap, grammar.gaps[i], grammar.gap_sigma[i]))
    if not ordered:
        return quality * presence_mult * 0.45
    arrangement = float(np.mean(ordered)) * (0.5 + 0.5 * float(np.mean(spacing)))
    return quality * presence_mult * (0.35 + 0.65 * arrangement)


def _offtarget_score(seq: str, grammar: Grammar, library: Dict[str, Motif]) -> float:
    vals = []
    for name in grammar.offtarget:
        hits = motif_hits(seq, library[name])
        vals.append(max((h[1] for h in hits), default=0.0))
    return float(np.mean(vals))


def _constraint_penalty(seq: str, grammar: Grammar) -> float:
    gc = sum(seq.count(b) for b in "GC") / len(seq)
    penalty = 0.0
    dev = abs(gc - grammar.gc_opt)
    if dev > 0.06:
        penalty += min(0.6, (dev - 0.06) * 6.0)
    # homopolymer runs
    run = 1
    for i in range(1, len(seq)):
        run = run + 1 if seq[i] == seq[i - 1] else 1
        if run >= 7:
            penalty += 0.08
    # low complexity: dominant dinucleotide frequency
    di = [seq[i : i + 2] for i in range(len(seq) - 1)]
    if di:
        vals, counts = np.unique(di, return_counts=True)
        frac = counts.max() / len(di)
        if frac > 0.22:
            penalty += min(0.4, (frac - 0.22) * 2.5)
    return float(min(1.0, penalty))


def _motif_spam_penalty(seq: str, grammar: Grammar, library: Dict[str, Motif]) -> float:
    penalty = 0.0
    for name in set(grammar.target) | set(grammar.offtarget):
        n = len([h for h in motif_hits(seq, library[name]) if h[1] > 0.7])
        if n > 3:
            penalty += 0.05 * (n - 3)
    return float(min(0.3, penalty))


class Oracle:
    """Frozen, hidden fitness function.  Never imported by candidate harnesses."""

    def __init__(self, env_id: int):
        self.library = build_library()
        self.grammar = make_grammar(env_id, self.library)

    def score(self, seq: str) -> Dict[str, float]:
        if len(seq) != LENGTH or any(b not in BASES for b in seq):
            return {"fitness": 0.0, "target": 0.0, "offtarget": 0.0, "penalty": 1.0, "invalid": 1.0}
        target = _best_ordered_hits(seq, self.grammar, self.library)
        offtarget = _offtarget_score(seq, self.grammar, self.library)
        penalty = _constraint_penalty(seq, self.grammar) + _motif_spam_penalty(seq, self.grammar, self.library)
        penalty = min(1.0, penalty)
        fitness = target * (1.0 - 0.55 * self.grammar.off_weight * offtarget) - 0.7 * penalty
        return {
            "fitness": float(max(0.0, min(1.0, fitness))),
            "target": float(target),
            "offtarget": float(offtarget),
            "penalty": float(penalty),
            "invalid": 0.0,
        }

    def score_batch(self, seqs: List[str]) -> List[Dict[str, float]]:
        return [self.score(s) for s in seqs]