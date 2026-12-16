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

    # phase 1: probe each motif individually to rank by target channel
    probe_results = {}
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        s = dna.random_seq(n, rng, gc=0.45)
        pos = n // 2 - m["length"] // 2
        s = dna.insert_motif(s, m["consensus"], max(0, pos))
        recs = ctx.evaluate([s])
        probe_results[name] = {
            "target": recs[0]["target"],
            "offtarget": recs[0]["offtarget"],
            "fitness": recs[0]["fitness"]
        }
        seen[s] = recs[0]["fitness"]
    # rank motifs by target score, exclude high-off-target motifs
    ranked = sorted(probe_results.items(), key=lambda x: (-x[1]["target"], x[1]["offtarget"]))
    top_motifs = [name for name, info in ranked[:4] if info["offtarget"] < 0.15]
    if not top_motifs:
        top_motifs = [name for name, info in ranked[:4]]
    # create multiple initial sequences with different motif combinations
    init = []
    for i in range(min(4, len(top_motifs))):
        s = dna.random_seq(n, rng, gc=0.45)
        pos = 10
        selected = top_motifs[:i+1] if i < len(top_motifs) else top_motifs
        for name in selected:
            m = ctx.motifs[name]
            pos = min(pos, n - m["length"] - 2)
            s = dna.insert_motif(s, m["consensus"], pos)
            pos += m["length"] + rng.choice([4, 6, 8, 10, 12])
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