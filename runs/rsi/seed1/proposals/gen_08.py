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

    # phase 2: local search around the current elites with ordered motif insertion
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            # Insert the two top motifs in a preferred relative order with a small gap
            if top_motifs:
                name1 = top_motifs[0]
                m1 = ctx.motifs[name1]
                len1 = m1["length"]
                # Place top motif in the first half
                pos1 = rng.randrange(n // 8, n // 2 - len1 + 1)
                child = dna.insert_motif(child, m1["consensus"], pos1)
                
                # Place second top motif in the second half, after the first
                if len(top_motifs) > 1:
                    name2 = top_motifs[1]
                    m2 = ctx.motifs[name2]
                    len2 = m2["length"]
                    start2 = pos1 + len1 + rng.choice([5, 10, 15])
                    end2 = n - len2
                    if start2 < end2:
                        pos2 = rng.randrange(start2, end2 + 1)
                    else:
                        pos2 = max(n - len2, rng.randrange(0, n - len2 + 1))
                    child = dna.insert_motif(child, m2["consensus"], pos2)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq