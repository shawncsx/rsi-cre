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
        for s, fit in zip(fresh, out):
            seen[s] = fit
            if fit > best_fit:
                best_fit, best_seq = fit, s
        return [(s, fit) for s, fit in zip(fresh, out)]

    # phase 1a: probe each motif alone to rank them by assay score
    motif_scores = {}
    probe_seqs = []
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        s = dna.random_seq(n, rng, gc=0.45)
        pos = rng.randrange(0, n - m["length"])
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_seqs.append((name, s))
    probe_batch = [s for _, s in probe_seqs]
    if probe_batch and ctx.remaining > 0:
        results = consider(probe_batch)
        for (name, _), (seq, fit) in zip(probe_seqs, results):
            motif_scores[name] = fit
    # keep only motifs that scored above the median (or top half if few motifs)
    if motif_scores:
        sorted_names = sorted(motif_scores, key=lambda nm: motif_scores[nm], reverse=True)
        n_keep = max(1, len(sorted_names) // 2)
        good_motifs = sorted_names[:n_keep]
    else:
        good_motifs = sorted(ctx.motifs)

    # phase 1b: broad random sampling using only the good motifs
    init = []
    n_init = min(32, max(8, ctx.budget // 4))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        if good_motifs and ctx.remaining > 0:
            name = rng.choice(good_motifs)
            m = ctx.motifs[name]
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