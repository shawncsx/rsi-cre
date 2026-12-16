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
            seen[s] = rec
            if rec > best_fit:
                best_fit, best_seq = rec, s
        return [(s, rec) for s, rec in zip(fresh, out)]

    # phase 1: probe each motif individually to rank by target score
    init = [dna.random_seq(n, rng, gc=0.45)]
    for name, m in ctx.motifs.items():
        seq = dna.random_seq(n, rng, gc=0.45)
        seq = dna.insert_motif(seq, m["consensus"], n // 2)
        init.append(seq)
    scored = consider(init)
    motif_scores = {}
    for i, name in enumerate(ctx.motifs.keys()):
        seq_key = init[i + 1]
        if seq_key in seen:
            rec = seen[seq_key]
            motif_scores[name] = rec
        else:
            motif_scores[name] = 0.0
    top_motifs = sorted(ctx.motifs.keys(), key=lambda x: motif_scores[x], reverse=True)
    chosen_motifs = top_motifs[:4]
    base = dna.random_seq(n, rng, gc=0.45)
    for i, name in enumerate(chosen_motifs):
        pos = (i + 1) * (n // 5)
        base = dna.insert_motif(base, ctx.motifs[name]["consensus"], pos)
    init.append(base)
    consider(init)

    # phase 2: local search around the current elites
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        # Ensure pool contains (seq, fitness) tuples where fitness is a float
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent, _ = pool[rng.randrange(len(pool))]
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