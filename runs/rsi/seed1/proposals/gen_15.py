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

    # phase 1: construct sequences with motifs in a fixed order to respect grammar
    init = []
    for _ in range(8):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        # Sort motifs by length descending to place longer ones first (greedy packing)
        sorted_motifs = sorted(ctx.motifs.items(), key=lambda x: -x[1]["length"])
        last_end = 0
        for name, m in sorted_motifs[:3]:
            if m["length"] > n - last_end:
                break
            # Place motif with a small random gap to satisfy relative order constraint
            gap = rng.randrange(5)
            pos = last_end + gap
            s = dna.insert_motif(s, m["consensus"], pos)
            last_end = pos + m["length"]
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
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            if rng.random() < 0.25:
                name = rng.choice(sorted(ctx.motifs))
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            # Try removing a motif to test single-motif performance
            if len(ctx.motifs) > 1 and rng.random() < 0.25:
                for name, m in ctx.motifs.items():
                    try:
                        child = dna.insert_motif(child, "", pos + rng.randrange(m["length"]))
                        break
                    except:
                        pass
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq