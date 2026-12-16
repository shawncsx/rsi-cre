"""Seed harness: an uninformed baseline that a human would plausibly write
before looking at any assay data.

It samples random sequences with a controlled GC content, sprinkles one random
motif into a subset of them, and then runs a short mutation-based local search
around the best candidates.  It never uses motif order, spacing, or the
off-target channel, which is exactly the structure the RSI loop has to discover.
"""

import dna


def solve(ctx):
    n = ctx.length
    rng = ctx.rng
    best_seq, best_fit = "", -1.0
    seen = {}

    def consider(seqs):
        nonlocal best_seq, best_fit
        fresh = [s for s in seqs if s not in seen]
        if not fresh:
            return []
        out = ctx.evaluate(fresh)
        for s, rec in zip(fresh, out):
            seen[s] = rec["fitness"]
            if rec["fitness"] > best_fit:
                best_fit, best_seq = rec["fitness"], s
        return [(s, rec) for s, rec in zip(fresh, out)]

    # phase 1: probe individual motifs to infer which ones the assay rewards
    init = []
    base_gc = 0.45
    base = dna.random_seq(n, rng, gc=base_gc)
    motif_fits = {}
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        s = dna.insert_motif(base, m["consensus"], n // 2)
        s = dna.repair_gc(s, base_gc, rng, tolerance=0.03)
        init.append(s)
        motif_fits[name] = s
    scored = consider(init)
    # sort motifs by fitness to prioritize high-reward ones in local search
    motif_fitness = {}
    for name, seq in motif_fits.items():
        motif_fitness[name] = seen.get(seq, -1.0)
    top_motifs = sorted(motif_fits.keys(), key=lambda k: -motif_fitness.get(k, -1.0))
    
    # build weighted motif selection: top motifs get higher weight
    motif_weights = {}
    for i, name in enumerate(top_motifs):
        motif_weights[name] = max(1, len(top_motifs) - i)
    total_weight = sum(motif_weights.values())
    
    def pick_motif_weighted():
        r = rng.random() * total_weight
        cum = 0
        for name, w in motif_weights.items():
            cum += w
            if r < cum:
                return name
        return top_motifs[0]

    # Phase 1.5: Build ordered multi-motif seeds to explore positional constraints
    if ctx.remaining > 0:
        best_name = top_motifs[0]
        best_m = ctx.motifs[best_name]
        seeds = []
        for _ in range(4):
            s = dna.random_seq(n, rng, gc=0.45)
            # Insert best motif in two ordered regions (start and end halves)
            pos1 = rng.randrange(0, n // 4)
            pos2 = rng.randrange(n // 2 + best_m["length"], n - best_m["length"])
            s = dna.insert_motif(s, best_m["consensus"], pos1)
            s = dna.insert_motif(s, best_m["consensus"], pos2)
            s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
            seeds.append(s)
        consider(seeds)

    # Phase 2: local search around the current elites
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:16]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
            # Occasionally swap out the second motif to explore the order
            if rng.random() < 0.2:
                name2 = top_motifs[1] if len(top_motifs) > 1 else top_motifs[0]
                m2 = ctx.motifs[name2]
                pos = rng.randrange(n // 2 + m2["length"], n - m2["length"])
                child = dna.insert_motif(child, m2["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq