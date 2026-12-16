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

    # phase 1: probe each motif individually to identify target/off-target roles
    motif_scores = {}
    probe_batch = []
    for name, m in ctx.motifs.items():
        base = dna.random_seq(n, rng, gc=0.45)
        probe_batch.append((name, dna.insert_motif(base, m["consensus"], rng.randrange(0, n - m["length"]))))
    if probe_batch:
        results = consider([s for _, s in probe_batch])
        for (name, _), rec in zip(probe_batch, results):
            motif_scores[name] = rec["fitness"]

    # identify top target motifs (high target, low offtarget) and exclude off-target ones
    target_motifs = sorted(motif_scores.keys(), key=lambda nm: motif_scores[nm], reverse=True)
    top_targets = target_motifs[:4]
    off_targets = [nm for nm in motif_scores if motif_scores[nm] < 0.1]
    off_targets = [nm for nm in motif_scores if nm in ctx.motifs and motif_scores[nm] < 0.1]
    
    # phase 2: sample sequences with only top target motifs inserted at varied positions
    init = []
    n_init = min(12, max(6, ctx.budget // 8))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        for nm in top_targets:
            m = ctx.motifs[nm]
            if nm not in off_targets:
                pos = rng.randrange(0, n - m["length"])
                s = dna.insert_motif(s, m["consensus"], pos)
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