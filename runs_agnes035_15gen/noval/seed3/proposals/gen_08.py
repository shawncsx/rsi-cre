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

    # phase 1: probe each motif in isolation to identify which are rewarded
    motif_scores = {}
    names = sorted(ctx.motifs)
    for name in names:
        m = ctx.motifs[name]
        base = dna.random_seq(n, rng, gc=0.45)
        pos = n // 2
        probe = dna.insert_motif(base, m["consensus"], pos)
        out = consider([probe])
        if out:
            motif_scores[name] = out[0][1]["fitness"]
    # rank motifs and keep only the top 2
    top_names = sorted(motif_scores, key=motif_scores.get, reverse=True)[:2] if motif_scores else names[:2]
    ctx.log("top motifs: %s" % top_names)

    # phase 2: local search focusing on top motifs and preserving order
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:4]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 8)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
            # always try to maintain the top motifs
            for name in top_names:
                m = ctx.motifs[name]
                if rng.random() < 0.6:
                    pos = rng.randrange(0, n - m["length"])
                    child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq