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

    # phase 1: broad random sampling with varied GC and no random motifs
    init = []
    n_init = min(2, max(2, ctx.budget // 12))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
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
            # Try inserting each motif at every possible position to find the best fit
            max_score = -1.0
            best_m_name = None
            best_pos = None
            for name in sorted(ctx.motifs):
                m = ctx.motifs[name]
                score = -1.0
                for pos in range(0, n - m["length"] + 1):
                    child_temp = dna.insert_motif(child, m["consensus"], pos)
                    res = ctx.evaluate([child_temp])
                    if res[0]["fitness"] > score:
                        score = res[0]["fitness"]
                if score > max_score:
                    max_score = score
                    best_m_name = name
                    best_pos = pos
            if max_score > 0.45: # Only insert if a motif placement improves the base sequence significantly
                child = dna.insert_motif(child, ctx.motifs[best_m_name]["consensus"], best_pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq