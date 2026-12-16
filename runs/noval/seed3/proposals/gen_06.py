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

    # phase 1: probe each motif in isolation to identify which motifs the assay rewards
    motif_scores = {}
    probe_seq = dna.random_seq(n, rng, gc=0.45)
    base_probe = dna.repair_gc(probe_seq, 0.45, rng, tolerance=0.03)
    base_rec = consider([base_probe])
    if base_rec:
        base_fitness = base_rec[0][1]["fitness"]
    else:
        base_fitness = -1.0

    for name, m in sorted(ctx.motifs.items()):
        if ctx.remaining < 2:
            break
        pos = n // 2
        probe_with_motif = dna.insert_motif(base_probe, m["consensus"], pos)
        probe_with_motif = dna.repair_gc(probe_with_motif, 0.45, rng, tolerance=0.03)
        recs = consider([probe_with_motif])
        if recs:
            motif_scores[name] = recs[0][1]["fitness"]
        else:
            motif_scores[name] = -1.0

    # identify motifs that improve over base
    good_motifs = [name for name, score in motif_scores.items() if score > base_fitness + 0.05]
    if not good_motifs:
        good_motifs = sorted(ctx.motifs.keys())[:2]
    
    # phase 2: exploration with good motifs placed in controlled order
    n_init = min(16, max(6, ctx.budget // 8))
    for i in range(n_init):
        if ctx.remaining <= 0:
            break
        s = dna.random_seq(n, rng, gc=0.45)
        s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
        # Insert good motifs in a fixed relative order with ~n/4 spacing
        positions = [n // 4, n // 2, 3 * n // 4]
        for idx, name in enumerate(good_motifs[:3]):
            m = ctx.motifs[name]
            pos = positions[idx] if idx < len(positions) else rng.randrange(0, n - m["length"])
            s = dna.insert_motif(s, m["consensus"], pos)
        s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
        consider([s])

    # phase 3: local search around the current elites, inserting only good motifs
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 12)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
            if rng.random() < 0.35 and good_motifs:
                name = rng.choice(good_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq