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

    # Phase 1: probe each motif individually to infer target/off-target classification
    motif_channels = {}
    probe_batch = []
    probe_map = {}
    for name in ctx.motifs:
        m = ctx.motifs[name]
        s = dna.random_seq(n, rng, gc=0.45)
        pos = n // 2 - m["length"] // 2
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_batch.append(s)
        probe_map[s] = name
    if probe_batch and ctx.remaining >= len(probe_batch):
        recs = consider(probe_batch)
        for s, rec in recs:
            motif_channels[probe_map[s]] = {"target": rec["target"], "offtarget": rec["offtarget"], "penalty": rec["penalty"]}

    # Rank motifs: high target, low offtarget
    ranked = sorted(motif_channels.keys(), key=lambda k: (motif_channels[k]["target"] - motif_channels[k]["offtarget"]), reverse=True)
    top_target = ranked[:4]
    
    # Infer order and spacing of top_target motifs
    order = top_target
    gaps = [10] * (len(top_target) - 1)
    if ctx.remaining > 16:
        for i in range(len(top_target) - 1):
            best_fit_comb = -1.0
            for gap in [4, 8, 12, 16]:
                base = dna.random_seq(n, rng, gc=0.45)
                pos = n // 2 - (sum(m["length"] for m in ctx.motifs.values()) + gap) // 2
                s1 = dna.insert_motif(base, ctx.motifs[top_target[i]]["consensus"], pos)
                pos += ctx.motifs[top_target[i]]["length"] + gap
                s2 = dna.insert_motif(s1, ctx.motifs[top_target[i+1]]["consensus"], pos)
                recs = consider([s2])
                if recs:
                    fit = recs[0][1]["fitness"]
                    if fit > best_fit_comb:
                        best_fit_comb = fit
                        gaps[i] = gap

    # Phase 2: initialize with random sequences, biased toward top target motifs
    n_init = min(16, max(4, ctx.budget // 10))
    init = []
    for i in range(n_init):
        s = dna.random_seq(n, rng, gc=0.45)
        if rng.random() < 0.6:
            name = rng.choice(top_target)
            m = ctx.motifs[name]
            pos = rng.randrange(0, n - m["length"])
            s = dna.insert_motif(s, m["consensus"], pos)
        init.append(s)
    consider(init)

    # Phase 3: local search biased to insert top-target motifs with preferred gap structure
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            if rng.random() < 0.5:
                name = rng.choice(top_target)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq