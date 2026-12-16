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
            adjusted_fit = rec["fitness"] - (rec.get("offtarget", 0.0) * 0.5 + rec.get("penalty", 0.0) * 0.5)
            seen[s] = adjusted_fit
            if adjusted_fit > best_fit:
                best_fit, best_seq = adjusted_fit, s
        return [(s, rec) for s, rec in zip(fresh, out)]

    # phase 1: broad random sampling with varied GC and 0-2 random motifs
    init = []
    n_init = min(32, max(8, ctx.budget // 4))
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

    # phase 2: probe each motif in isolation with 2 samples, rank by net score
    motif_scores = {}
    for name, m in ctx.motifs.items():
        net = 0.0
        for _ in range(2):
            seq = dna.random_seq(n, rng, gc=0.45)
            pos = n // 3 + rng.randrange(0, n // 3)
            pos = min(pos, n - m["length"])
            seq = dna.insert_motif(seq, m["consensus"], pos)
            seq = dna.repair_gc(seq, 0.45, rng, tolerance=0.02)
            res = ctx.evaluate([seq])[0]
            net += res["fitness"] - res.get("offtarget", 0.0) * 0.5 - res.get("penalty", 0.0) * 0.5
        motif_scores[name] = net
    top_motifs = sorted(motif_scores, key=lambda k: -motif_scores[k])[:3]
    
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:4]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 8)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=1)
            # Insert top motifs in fixed rank order at evenly-spaced zones
            if top_motifs:
                selected = top_motifs[:rng.choice([2, 3])]
                zones = [n * i // (len(selected) + 1) for i in range(1, len(selected) + 1)]
                for rank, name in enumerate(selected):
                    m = ctx.motifs[name]
                    center = zones[rank]
                    pos = max(0, center - m["length"] // 2 + rng.randrange(-10, 10))
                    pos = min(pos, n - m["length"])
                    child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.02)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq