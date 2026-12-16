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

    # phase 1: probe individual motifs to infer assay preferences
    init = []
    n_probe = min(len(ctx.motifs) + 4, ctx.budget // 2)
    base_seqs = []
    for i in range(4):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        base_seqs.append(s)
        init.append(s)
    for name in list(ctx.motifs.keys())[:n_probe - 4]:
        m = ctx.motifs[name]
        parent = base_seqs[0]
        pos = n // 2 - m["length"] // 2
        s = dna.insert_motif(parent, m["consensus"], pos)
        s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
        init.append(s)
    scored = consider(init)

    # phase 2: local search with motif-aware mutations
    safe_motifs = list(ctx.motifs.keys())
    last_result_offtarget = 0.0
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
            # only insert motifs that likely contribute positively (skip off-target-heavy ones if known)
            if rng.random() < 0.4 and safe_motifs:
                name = rng.choice(safe_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        results = consider(batch)
        if not results:
            break
        
        if results:
            last_result_offtarget = results[-1][1].get("offtarget", 0.0)
            if last_result_offtarget > 0.2:
                # If we saw high off-target, we should be more conservative or filter motifs
                # For now, just log it. We don't have per-motif off-target data easily.
                pass

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq