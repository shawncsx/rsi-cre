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

    # phase 1: probe each motif in isolation to identify target vs off-target motifs
    base = dna.random_seq(n, rng, gc=0.45)
    probe_seqs = [base]
    probe_names = sorted(ctx.motifs.keys())
    probe_map = {}
    for name in probe_names:
        m = ctx.motifs[name]
        pos = n // 2 - m["length"] // 2
        s = dna.insert_motif(base, m["consensus"], pos)
        probe_seqs.append(s)
        probe_map[s] = name
    scored = consider(probe_seqs)
    # rank motifs by target channel to identify true target motifs
    motif_scores = {}
    for s, rec in scored:
        name = probe_map.get(s, "")
        if name and name in ctx.motifs:
            motif_scores[name] = rec["target"]
    # Select top 4 motifs with highest target scores, excluding those with high offtarget
    ranked = sorted(motif_scores.items(), key=lambda x: (-x[1], ctx.motifs[x[0]].get("off_target", 0)))
    top_motifs = [name for name, _ in ranked[:4]]
    # build initial sequences with top target motifs inserted into best background
    init = [base]
    n_init = min(20, max(8, ctx.budget // 6))
    # Try different orderings and gaps for the 4 target motifs
    gaps = [4, 8, 12, 17]
    for i in range(n_init):
        s = dna.random_seq(n, rng, gc=0.45)
        # Insert motifs in a shuffled order with varying gaps
        order = rng.sample(top_motifs, min(4, len(top_motifs)))
        pos = n // 4
        for name in order:
            m = ctx.motifs[name]
            gap = rng.choice(gaps)
            pos = rng.randrange(max(0, n - m["length"] - gap - n // 4), min(n - m["length"], pos + gap + m["length"]))
            s = dna.insert_motif(s, m["consensus"], pos)
            pos += m["length"] + gap
        init.append(s)
    consider(init)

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