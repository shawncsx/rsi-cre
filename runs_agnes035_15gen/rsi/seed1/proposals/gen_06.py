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
    init = []
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        s = dna.insert_motif(base, m["consensus"], n // 2)
        s = dna.repair_gc(s, base_gc, rng, tolerance=0.03)
        init.append(s)
    scored = consider(init)
    # sort motifs by fitness to prioritize high-reward ones in local search
    motif_fitness = {}
    motif_offtarget = {}
    motif_penalty = {}
    # Map sequence to motif name for easy lookup
    seq_to_motif = {}
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        s = dna.insert_motif(base, m["consensus"], n // 2)
        s = dna.repair_gc(s, base_gc, rng, tolerance=0.03)
        seq_to_motif[s] = name
        
    for seq in init:
        rec = seen.get(seq, {"fitness": -1.0, "offtarget": 0.0, "penalty": 0.0})
        name = seq_to_motif.get(seq)
        if name:
            motif_fitness[name] = rec.get("fitness", -1.0)
            motif_offtarget[name] = rec.get("offtarget", 0.0)
            motif_penalty[name] = rec.get("penalty", 0.0)
    
    # Rank motifs by net benefit: fitness - offtarget - penalty
    def motif_net_score(name):
        return motif_fitness.get(name, -1.0) - 1.5 * motif_offtarget.get(name, 0.0) - 2.0 * motif_penalty.get(name, 0.0)
    
    top_motifs = sorted(motif_fitness.keys(), key=lambda k: -motif_net_score(k))
    
    # build weighted motif selection: top motifs get higher weight, but exclude high-risk motifs
    motif_weights = {}
    for i, name in enumerate(top_motifs):
        net_s = motif_net_score(name)
        if net_s < 0 and i >= len(top_motifs) // 3:
            # Penalize motifs in the bottom third that have negative net score
            continue
        motif_weights[name] = max(1, len(top_motifs) - i)
    
    if not motif_weights:
        # Fallback: use all motifs with equal weight
        for i, name in enumerate(top_motifs):
            motif_weights[name] = 1
    
    total_weight = sum(motif_weights.values())
    
    def pick_motif_weighted():
        r = rng.random() * total_weight
        cum = 0
        for name, w in motif_weights.items():
            cum += w
            if r < cum:
                return name
        return top_motifs[0]

    # phase 2: local search around the current elites
    while ctx.remaining > 0:
        if not seen:
            break
        # Ensure we sort by fitness value (float), not by the dictionary object
        pool = sorted([k for k in seen], key=lambda k: -seen[k]["fitness"])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            if rng.random() < 0.4:
                name = pick_motif_weighted()
                m = ctx.motifs[name]
                # prefer positions near center for top motifs, random for others
                if name in top_motifs[:len(top_motifs)//2 + 1]:
                    pos = rng.randrange(n // 4, n * 3 // 4 - m["length"] + 1)
                else:
                    pos = rng.randrange(0, n - m["length"] + 1)
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq