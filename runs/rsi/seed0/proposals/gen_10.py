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
    n_init = min(24, max(8, ctx.budget // 8))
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

    # phase 2: probe motifs individually to rank them by fitness contribution
    motif_rank = {}
    probe_budget = min(ctx.remaining, len(ctx.motifs))
    if probe_budget > 0:
        probe_seqs = []
        for name in list(ctx.motifs)[:probe_budget]:
            s = dna.random_seq(n, rng, gc=0.45)
            m = ctx.motifs[name]
            pos = n // 2 - m["length"] // 2
            probe_seqs.append(dna.insert_motif(s, m["consensus"], pos))
        probe_out = consider(probe_seqs)
        for s, rec in probe_out:
            # identify which motif was inserted by finding it
            for name, m in ctx.motifs.items():
                if m["consensus"] in s:
                    motif_rank[name] = rec["fitness"]
                    break

    # phase 3: local search biased toward top-ranked motifs, fewer insertions
    top_motifs = sorted(motif_rank.items(), key=lambda kv: -kv[1])[:3]
    top_names = [nm for nm, _ in top_motifs] if top_motifs else list(ctx.motifs)[:2]

    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 12)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
            # insert at most one top-ranked motif with moderate probability
            if rng.random() < 0.35 and top_names:
                mname = rng.choice(top_names)
                mm = ctx.motifs[mname]
                pos = rng.randrange(0, max(1, n - mm["length"]))
                child = dna.insert_motif(child, mm["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq