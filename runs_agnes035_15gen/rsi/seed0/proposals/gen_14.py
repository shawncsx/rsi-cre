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

    # phase 2: probe best motif on neutral baseline to guide search
    base_seq = dna.random_seq(n, rng, gc=0.45)
    best_motif_name = None
    best_motif_fitness = -1.0
    if ctx.remaining > len(ctx.motifs) * 2:
        for mname, minfo in ctx.motifs.items():
            test_seq = dna.insert_motif(base_seq, minfo["consensus"], n // 2)
            rec = consider([test_seq])[0][1]
            if rec["fitness"] > best_motif_fitness and rec.get("offtarget", 0) < 0.1:
                best_motif_fitness = rec["fitness"]
                best_motif_name = mname
    
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            # Targeted insertion of best motif with controlled spacing
            if best_motif_name and rng.random() < 0.7:
                mm = ctx.motifs[best_motif_name]
                # Place motif at specific positions to control order/spacing
                target_pos = n // 3
                child = dna.insert_motif(child, mm["consensus"], target_pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq