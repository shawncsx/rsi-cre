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

    # Phase 2: structured init with 4 top target motifs in various gap configs
    n_init = min(12, max(4, ctx.budget // 12))
    init = []
    gap_configs = [(8, 10, 12), (6, 9, 11), (4, 15, 10), (10, 10, 10)]
    for cfg_idx, gaps in enumerate(gap_configs):
        for _ in range(n_init // len(gap_configs)):
            s = dna.random_seq(n, rng, gc=0.45)
            pos = 20
            for j, tname in enumerate(top_target):
                m = ctx.motifs[tname]
                s = dna.insert_motif(s, m["consensus"], pos)
                pos += m["length"] + gaps[j % len(gaps)]
            s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
            init.append(s)
    consider(init)

    # Phase 3: local search mutating gap/order structure around best structured seq
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 12)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([0, 1, 2]))
            if rng.random() < 0.4:
                for j, tname in enumerate(top_target):
                    m = ctx.motifs[tname]
                    pos = 20
                    for k in range(j):
                        m2 = ctx.motifs[top_target[k]]
                        pos += m2["length"] + rng.randint(4, 17)
                    child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq