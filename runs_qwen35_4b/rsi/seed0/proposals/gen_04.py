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

    # phase 1: probe single motifs to find the best rewarded ones and their order
    best_m_names = []
    m_scores = {}
    n_init = min(8, max(4, ctx.budget // 6))
    best_m_score = -1.0
    
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        gc = 0.42 + 0.06 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        pos = rng.randrange(0, n - m["length"])
        s = dna.insert_motif(s, m["consensus"], pos)
        fit = ctx.evaluate([s])[0]["fitness"]
        if fit > best_m_score:
            best_m_score = fit
            best_m_names = [name]
    # Sort motifs by score descending
    sorted_motifs = sorted(ctx.motifs.keys(), key=lambda x: m_scores[x], reverse=True)
    best_m_name = sorted_motifs[0]
    best_m_fit = m_scores[best_m_name]
    # build initial population with the best single motif
    init = []
    for _ in range(min(16, max(8, ctx.budget // 4))):
        gc = 0.42 + 0.06 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        pos = rng.randrange(0, n - ctx.motifs[best_m_name]["length"])
        s = dna.insert_motif(s, ctx.motifs[best_m_name]["consensus"], pos)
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
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq
        m = ctx.motifs[name]
        gc = 0.42 + 0.06 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        pos = rng.randrange(0, n - m["length"])
        s = dna.insert_motif(s, m["consensus"], pos)
        fit = ctx.evaluate([s])[0]["fitness"]
        if fit > best_m_score:
            best_m_score = fit
            best_m_names = [name]
    # Sort motifs by score descending
    sorted_motifs = sorted(ctx.motifs.keys(), key=lambda x: m_scores[x], reverse=True)
    best_m_name = sorted_motifs[0]
    best_m_fit = m_scores[best_m_name]
    # build initial population with the best single motif
    init = []
    for _ in range(min(16, max(8, ctx.budget // 4))):
        gc = 0.42 + 0.06 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        pos = rng.randrange(0, n - ctx.motifs[best_m_name]["length"])
        s = dna.insert_motif(s, ctx.motifs[best_m_name]["consensus"], pos)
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
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq