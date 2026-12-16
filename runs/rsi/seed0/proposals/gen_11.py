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

    # phase 1: broad random sampling with varied GC and 0-2 random motifs
    init = []
    n_init = min(24, max(8, ctx.budget // 8))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        for _ in range(rng.randrange(0, 3)):
            name = rng.choice(sorted(ctx.motifs))
            m = ctx.motifs[name]
            pos = rng.randrange(0, n - m["length"])
            s = dna.insert_motif(s, m["consensus"], pos)
        init.append(s)
    scored = consider(init)

    # phase 2: probe motifs in isolation to find high-scoring ones
    if ctx.remaining > 2 * len(ctx.motifs) + 4:
        base_seq = dna.random_seq(n, rng, gc=0.45)
        base_seq = dna.repair_gc(base_seq, 0.45, rng, tolerance=0.02)
        motif_scores = {}
        for mname, mdef in ctx.motifs.items():
            probe = dna.insert_motif(base_seq, mdef["consensus"], n // 3)
            probe2 = dna.insert_motif(base_seq, mdef["consensus"], 2 * n // 3)
            batch = [probe, probe2]
            scored = consider(batch)
            best_for_motif = max((rec["fitness"] for s, rec in scored), default=-1.0)
            motif_scores[mname] = best_for_motif
        # keep only top motifs (up to 3)
        top_motifs = sorted(motif_scores, key=lambda k: -motif_scores[k])[:3]
        # initialize pool with best single-motif sequences plus top-2 combined
        top_names = top_motifs[:2]
        if len(top_names) >= 2:
            combo = dna.random_seq(n, rng, gc=0.45)
            combo = dna.repair_gc(combo, 0.45, rng, tolerance=0.02)
            combo = dna.insert_motif(combo, ctx.motifs[top_names[0]]["consensus"], n // 4)
            combo = dna.insert_motif(combo, ctx.motifs[top_names[1]]["consensus"], 3 * n // 4)
            consider([combo])
    else:
        top_motifs = []

    # phase 3: local search guided by discovered motifs
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:6]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 12)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
            if top_motifs and rng.random() < 0.4:
                mname = rng.choice(top_motifs)
                mm = ctx.motifs[mname]
                pos = rng.randrange(0, max(1, n - mm["length"]))
                child = dna.insert_motif(child, mm["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq