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
    n_init = min(48, max(8, ctx.budget // 3))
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

    # probe motifs by re-evaluating with-motif variants around known elites
    motif_scores = {name: 0.0 for name in ctx.motifs}
    for name in ctx.motifs:
        if ctx.remaining < 2:
            break
        m = ctx.motifs[name]
        base = max(seen, key=seen.get, default=best_seq) if seen else best_seq
        with_motif = dna.insert_motif(base, m["consensus"], n // 2)
        if with_motif not in seen:
            consider([with_motif])
        base_fit = seen.get(base, 0.0)
        motif_fit = seen.get(with_motif, 0.0)
        if base in seen and with_motif in seen:
            motif_scores[name] = motif_fit - base_fit
    # Sort motifs by estimated benefit
    sorted_motifs = sorted(motif_scores.items(), key=lambda x: x[1], reverse=True)
    top_motifs = [name for name, _ in sorted_motifs if _ > 0][:3] or sorted(ctx.motifs)[:2]

    # phase 2: local search around the current elites with informed motif insertion
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 12)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
            if top_motifs and rng.random() < 0.4:
                name = rng.choice(top_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq