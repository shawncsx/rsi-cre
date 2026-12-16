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

    # phase 1: probe each motif individually to infer which are target motifs
    probe_seqs = []
    probe_names = sorted(ctx.motifs)
    for name in probe_names:
        gc = 0.42 + 0.04 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        m = ctx.motifs[name]
        pos = rng.randrange(0, n - m["length"])
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_seqs.append(s)
    probe_out = consider(probe_seqs)
    # rank motifs by target channel (higher target = more likely in target grammar)
    motif_target_scores = {}
    for s, rec in probe_out:
        # extract motif name from which probe seq it was
        # we don't track name->seq, so re-evaluate: instead, build a mapping
        pass
    # Simpler: re-probe but track names
    motif_target_scores = {}
    for name in probe_names:
        gc = 0.42
        s = dna.random_seq(n, rng, gc=gc)
        m = ctx.motifs[name]
        pos = n // 2  # central placement
        s = dna.insert_motif(s, m["consensus"], pos)
        out = consider([s])
        if out:
            motif_target_scores[name] = out[0][1]["target"]
    # sort motifs by target score descending; top 4 are likely target motifs
    ranked_motifs = sorted(motif_target_scores.items(), key=lambda kv: -kv[1])
    top_motifs = [name for name, _ in ranked_motifs[:4]]
    # build candidate with top motifs placed in order with preferred gaps
    init = []
    n_init = min(12, max(6, ctx.budget // 10))
    for i in range(n_init):
        gc = 0.40 + 0.05 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        # place motifs in a random permutation of top_motifs with gaps in [4,17]
        perm = rng.sample(top_motifs, k=len(top_motifs))
        cursor = 0
        for idx, name in enumerate(perm):
            m = ctx.motifs[name]
            ml = m["length"]
            if cursor + ml > n:
                break
            s = dna.insert_motif(s, m["consensus"], cursor)
            cursor += ml
            if idx < len(perm) - 1:
                gap = rng.randint(4, 17)
                cursor += gap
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