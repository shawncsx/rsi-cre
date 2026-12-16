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

    # phase 1a: probe each motif individually to find which ones help
    probe_seqs = []
    probe_map = []
    for name, m in ctx.motifs.items():
        base = dna.random_seq(n, rng, gc=0.45)
        for frac in [0.25, 0.50, 0.75]:
            pos = int(frac * (n - m["length"]))
            s = dna.insert_motif(base, m["consensus"], pos)
            probe_seqs.append(s)
            probe_map.append((s, name))
    consider(probe_seqs)
    # rank motifs by mean fitness of their probe sequences
    motif_scores = {}
    for s, name in probe_map:
        motif_scores.setdefault(name, []).append(seen.get(s, 0.0))
    top_motif = max(motif_scores, key=lambda k: sum(motif_scores[k]) / len(motif_scores[k])) if motif_scores else None

    # phase 1b: broader random sampling with top motif only
    init = []
    n_init = min(16, max(8, ctx.budget // 8))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        if top_motif:
            m = ctx.motifs[top_motif]
            pos = rng.randrange(0, n - m["length"])
            s = dna.insert_motif(s, m["consensus"], pos)
        init.append(s)
    scored = consider(init)

    # phase 2: local search around the current elites using top motif
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool or ctx.remaining <= 0:
            break
        batch = []
        width = max(1, min(12, ctx.remaining))
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            # only insert the top-scoring motif to keep off-target low
            if rng.random() < 0.30 and top_motif:
                m = ctx.motifs[top_motif]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq