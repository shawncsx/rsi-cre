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
    motif_offtarget = {}
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        s = dna.insert_motif(base, m["consensus"], n // 2)
        s = dna.repair_gc(s, base_gc, rng, tolerance=0.03)
        init.append(s)
        motif_fits[name] = s
    scored = consider(init)
    # Use off-target channel to suppress motifs that increase off-target cost
    motif_fitness = {}
    motif_off = {}
    for name, seq in motif_fits.items():
        rec = seen.get(seq)
        if rec:
            fitness_val = rec["fitness"] if isinstance(rec, dict) else float(rec)
            off_val = rec.get("offtarget", 0.0) if isinstance(rec, dict) else 0.0
            motif_fitness[name] = fitness_val - 1.5 * off_val
        else:
            motif_fitness[name] = -1.0
        motif_off[name] = off_val if rec else 0.0
    
    # Sort by net fitness (accounting for off-target penalty)
    top_motifs = sorted(motif_fits.keys(), key=lambda k: -motif_fitness.get(k, -1.0))
    
    # Heavily penalize motifs with high off-target in weighting
    motif_weights = {}
    for i, name in enumerate(top_motifs):
        base_w = max(1, len(top_motifs) - i)
        off_penalty = motif_off.get(name, 0.0)
        motif_weights[name] = max(0.1, base_w * (1.0 - 2.0 * off_penalty))
    
    total_weight = sum(motif_weights.values())
    if total_weight < 1e-6:
        total_weight = 1.0
        for name in motif_weights:
            motif_weights[name] = 1.0
    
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
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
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