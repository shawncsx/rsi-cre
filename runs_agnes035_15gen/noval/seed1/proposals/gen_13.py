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

    # phase 1: probe individual motifs to identify high-reward ones
    init = []
    n_init = min(48, max(8, ctx.budget // 4))
    for i in range(n_init):
        gc = 0.40 + 0.05 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        if i < len(ctx.motifs):
            name = sorted(ctx.motifs)[i]
            m = ctx.motifs[name]
            pos = rng.randrange(0, n - m["length"])
            s = dna.insert_motif(s, m["consensus"], pos)
        else:
            for _ in range(rng.randrange(0, 2)):
                name = rng.choice(sorted(ctx.motifs))
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                s = dna.insert_motif(s, m["consensus"], pos)
        init.append(s)
    scored = consider(init)
    
    # Identify top 4 motifs by (fitness - 2*offtarget) to prioritize high-reward, low-off-target-risk motifs
    motif_scores = {}
    motif_risk = {}
    for s, rec in scored:
        for name in ctx.motifs:
            if ctx.motifs[name]["consensus"] in s:
                motif_scores.setdefault(name, []).append(rec["fitness"])
                motif_risk.setdefault(name, []).append(rec["offtarget"])
                
    def motif_quality(name):
        avg_fit = sum(motif_scores.get(name, [0.0])) / len(motif_scores.get(name, [1]))
        avg_off = sum(motif_risk.get(name, [0.0])) / len(motif_risk.get(name, [1]))
        return avg_fit - 2.0 * avg_off

    ranked_motifs = sorted(ctx.motifs.keys(), key=motif_quality, reverse=True)
    preferred_names = ranked_motifs[:4] if ranked_motifs else sorted(ctx.motifs)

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
            if rng.random() < 0.50:
                name = rng.choice(preferred_names)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.48, rng, tolerance=0.05)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq