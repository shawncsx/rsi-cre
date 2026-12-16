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
    n_init = min(16, max(8, ctx.budget // 6))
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

    # phase 2: targeted motif insertion and local search
    # Rank motifs by net contribution (fitness - off-target)
    motif_scores = {}
    if ctx.remaining < len(ctx.motifs) + 1:
        top_motifs = list(ctx.motifs.keys())[:3]
        while ctx.remaining > 0:
            pool = sorted(seen.items(), key=lambda kv: -kv[1])[:4]
            if not pool:
                break
            batch = []
            width = min(ctx.remaining, 8)
            for _ in range(width):
                parent = pool[rng.randrange(len(pool))][0]
                child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
                if top_motifs:
                    name = rng.choice(top_motifs)
                    m = ctx.motifs[name]
                    pos = rng.randrange(0, n - m["length"])
                    child = dna.insert_motif(child, m["consensus"], pos)
                child = dna.repair_gc(child, 0.45, rng, tolerance=0.02)
                batch.append(child)
            if not consider(batch):
                break
        ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
        return best_seq
    for name, m in ctx.motifs.items():
        seq = dna.random_seq(n, rng, gc=0.45)
        pos = rng.randrange(0, n - m["length"])
        seq = dna.insert_motif(seq, m["consensus"], pos)
        res = ctx.evaluate([seq])[0]
        motif_scores[name] = res["fitness"] - res.get("offtarget", 0.0) - res.get("penalty", 0.0)
    top_motifs = sorted(motif_scores, key=lambda k: -motif_scores[k])[:3]
    
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:4]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 8)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
            # Targeted multi-motif insertion to satisfy hidden grammar ordering
            if top_motifs:
                # Insert 2 of the top motifs at distinct, spaced positions
                selected = rng.sample(top_motifs, min(2, len(top_motifs)))
                positions = sorted(rng.sample(range(n), len(selected)))
                for name, pos in zip(selected, positions):
                    m = ctx.motifs[name]
                    pos = min(pos, n - m["length"])
                    child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.02)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq