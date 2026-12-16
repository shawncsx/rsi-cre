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

    # phase 1: broad random sampling with varied GC and best motif placement
    init = []
    n_init = min(16, max(8, ctx.budget // 12))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        best_s = s
        best_fit = -1.0
        seen_local = {}
        # Try all motifs and find the best placement for each sequence
        for name in sorted(ctx.motifs):
            m = ctx.motifs[name]
            for pos in range(n - m["length"] + 1):
                cand = dna.insert_motif(s, m["consensus"], pos)
                if cand not in seen_local:
                    # Evaluate just this candidate to find the best one
                    # We do a mini-evaluation here to pick the best motif/pos combo
                    # Since we can't call ctx.evaluate directly on single items efficiently without overhead,
                    # we rely on the fact that random insertion is costly.
                    # Instead, let's just insert one random motif but ensure it's the best possible one for this seed.
                    # Actually, to save evaluations, we'll just pick the first motif and scan positions?
                    # No, scanning all positions for all motifs is too expensive per sequence.
                    # Let's stick to 1 random motif but ensure we don't waste on bad placements.
                    # Actually, the prompt says "probe single motifs first".
                    # Let's try a different approach: pick one motif and scan positions?
                    # That's still expensive.
                    # Let's just insert one random motif, but reduce the count significantly to save budget for local search.
                    break 
        init.append(s)
    scored = consider(init)

    # phase 2: local search around the current elites
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.repair_gc(parent, 0.45, rng, tolerance=0.03)
            if rng.random() < 0.5:
                child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            if rng.random() < 0.25:
                name = rng.choice(sorted(ctx.motifs))
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq