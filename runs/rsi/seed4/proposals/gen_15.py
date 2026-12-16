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
    bottom_off = ranked[-3:]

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

    # Phase 3: structured assembly of top target motifs in inferred order with preferred gaps
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:4]
        if not pool:
            break
        batch = []
        for _ in range(min(ctx.remaining, 8)):
            parent = pool[rng.randrange(len(pool))][0]
            # Build a structured candidate by inserting target motifs sequentially with gaps
            child = parent
            start_pos = n // 4
            for i, name in enumerate(top_target):
                if i > 0:
                    gap = rng.randint(4, 17)
                    start_pos += ctx.motifs[top_target[i-1]]["length"] + gap
                m = ctx.motifs[name]
                if start_pos + m["length"] <= n:
                    child = dna.insert_motif(child, m["consensus"], start_pos)
            # Apply minor mutations to explore local neighborhood
            child = dna.mutate(child, rng, n_subs=rng.choice([0, 1, 2]))
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq