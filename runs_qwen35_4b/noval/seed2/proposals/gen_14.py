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

    # phase 1: probe single motifs first to identify rewarded motifs before broad sampling
    init = []
    n_probe = min(1, max(1, ctx.budget // 64))
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        best_s = s
        best_fit = -1.0
        seen_local = {}
        # Probe this single motif at a few positions to find its best placement
        for pos in range(min(5, n - m["length"] + 1)):
            cand = dna.insert_motif(s, m["consensus"], pos)
            if cand not in seen_local:
                # Evaluate just this candidate to find the best one
                out = ctx.evaluate([cand])
                fit = out[0]["fitness"]
                seen_local[cand] = fit
                if fit > best_fit:
                    best_fit, best_s = fit, cand
        init.append(best_s)
    scored = consider(init)

    # phase 2: local search around the current elites
    while ctx.remaining > 0 and len(ctx.spent) < ctx.budget:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:4]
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