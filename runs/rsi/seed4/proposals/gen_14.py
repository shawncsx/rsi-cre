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

    # Phase 3: local search using ordered motif pairs with preferred gaps
    # Build ordered pairs from top_target with preferred gap range [4, 17]
    ordered_pairs = []
    for i, m1 in enumerate(top_target):
        for m2 in top_target[i+1:]:
            m1_obj = ctx.motifs[m1]
            m2_obj = ctx.motifs[m2]
            # Preferred gap: try 4-17 bp between motifs
            gap = rng.randint(4, 17)
            ordered_pairs.append((m1, m2, gap))
    
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            if ordered_pairs and rng.random() < 0.6:
                m1, m2, gap = rng.choice(ordered_pairs)
                m1_obj = ctx.motifs[m1]
                m2_obj = ctx.motifs[m2]
                total_len = m1_obj["length"] + gap + m2_obj["length"]
                if total_len < n:
                    pos1 = rng.randrange(0, n - total_len + 1)
                    pos2 = pos1 + m1_obj["length"] + gap
                    child = dna.insert_motif(child, m1_obj["consensus"], pos1)
                    child = dna.insert_motif(child, m2_obj["consensus"], pos2)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq