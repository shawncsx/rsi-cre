"""Archive of harnesses, in the spirit of the Darwin Gödel Machine.

Every accepted variant is kept with its parent link and its validation score.
Parent selection is proportional to a softmax over scores and inversely
proportional to how many children a node already has, so that strong but
under-explored lineages keep receiving budget.  Nodes that are not the current
best remain in the archive: they can act as stepping stones later.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Node:
    node_id: int
    gen: int
    parent: Optional[int]
    source: str
    score: float
    train_score: float = 0.0
    detail: Dict = field(default_factory=dict)
    n_children: int = 0
    accepted: bool = True
    origin: str = "seed"


class Archive:
    def __init__(self, capacity: int = 32, temperature: float = 0.02):
        self.capacity = capacity
        self.temperature = temperature
        self.nodes: List[Node] = []
        self._next_id = 0

    def add(self, source: str, score: float, gen: int, parent: Optional[int],
            train_score: float = 0.0, detail: Optional[Dict] = None, origin: str = "mutation") -> Node:
        node = Node(self._next_id, gen, parent, source, score, train_score, detail or {}, origin=origin)
        self._next_id += 1
        self.nodes.append(node)
        if parent is not None:
            p = self.get(parent)
            if p is not None:
                p.n_children += 1
        self._evict()
        return node

    def get(self, node_id: int) -> Optional[Node]:
        for n in self.nodes:
            if n.node_id == node_id:
                return n
        return None

    def best(self) -> Node:
        return max(self.nodes, key=lambda n: n.score)

    def _evict(self) -> None:
        if len(self.nodes) <= self.capacity:
            return
        seed = [n for n in self.nodes if n.origin == "seed"]
        pool = [n for n in self.nodes if n.origin != "seed"]
        keep_seed = seed[:1]
        pool.sort(key=lambda n: n.score, reverse=True)
        self.nodes = keep_seed + pool[: self.capacity - len(keep_seed)]

    def sample_parent(self, rng: random.Random, mode: str = "score") -> Node:
        if mode == "best":
            return self.best()
        best = self.best().score
        # keep the search local: distant lineages are only revisited when they
        # are nearly as good as the incumbent
        pool = [n for n in self.nodes if n.score >= best - 0.05] or self.nodes
        if rng.random() < 0.55:
            return max(pool, key=lambda n: n.score)
        weights = []
        for n in pool:
            w = math.exp((n.score - best) / self.temperature) / (1.0 + n.n_children)
            weights.append(w)
        total = sum(weights)
        r = rng.random() * total
        acc = 0.0
        for n, w in zip(pool, weights):
            acc += w
            if r <= acc:
                return n
        return pool[-1]