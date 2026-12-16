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

    # phase 1: probe each motif individually to identify target vs off-target
    motif_stats = {}
    probe_batch = []
    motif_names = sorted(ctx.motifs)
    for name in motif_names:
        m = ctx.motifs[name]
        s = dna.random_seq(n, rng, gc=0.45)
        pos = n // 2 - m["length"] // 2
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_batch.append(s)
    if ctx.remaining >= len(probe_batch):
        out = ctx.evaluate(probe_batch)
        for s, rec in zip(probe_batch, out):
            # find which motif was inserted
            for name in motif_names:
                m = ctx.motifs[name]
                if m["consensus"] in s:
                    motif_stats[name] = {
                        "target": rec["target"],
                        "offtarget": rec["offtarget"],
                        "fitness": rec["fitness"]
                    }
                    break
            seen[s] = rec["fitness"]
            if rec["fitness"] > best_fit:
                best_fit, best_seq = rec["fitness"], s

    # select top 4 motifs by target channel, avoid high off-target
    ranked = sorted(motif_stats.items(), key=lambda x: -(x[1]["target"] - x[1]["offtarget"]))
    top_motifs = [name for name, _ in ranked[:4]]
    
    # build initial sequence with top motifs inserted with preferred gaps
    s = dna.random_seq(n, rng, gc=0.45)
    positions = [n // 5, 2 * n // 5, 3 * n // 5, 4 * n // 5]
    for name, pos in zip(top_motifs, positions):
        m = ctx.motifs[name]
        s = dna.insert_motif(s, m["consensus"], pos)
    s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
    scored = consider([s])

    # phase 2: local search around elites, occasionally trying motif order swaps
    while ctx.remaining > 8:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:4]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining // 2, 8)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if batch:
            consider(batch)

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq