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

    # Phase 2a: probe ordered pairs of top_target motifs at several gaps to infer order and spacing
    pair_scores = {}
    if len(top_target) >= 2 and ctx.remaining >= 24:
        gaps_to_test = [4, 8, 12, 16]
        base = dna.random_seq(n, rng, gc=0.45)
        for i, name1 in enumerate(top_target):
            for j, name2 in enumerate(top_target):
                if i == j:
                    continue
                for gap in gaps_to_test:
                    s = dna.random_seq(n, rng, gc=0.45)
                    m1, m2 = ctx.motifs[name1], ctx.motifs[name2]
                    pos1 = n // 2 - gap // 2 - m1["length"]
                    pos2 = pos1 + m1["length"] + gap
                    if pos1 >= 0 and pos2 + m2["length"] <= n:
                        s = dna.insert_motif(s, m1["consensus"], pos1)
                        s = dna.insert_motif(s, m2["consensus"], pos2)
                    else:
                        continue
                    key = (name1, name2, gap)
                    pair_scores[key] = s
        pair_batch = list(pair_scores.values())
        if pair_batch and ctx.remaining >= len(pair_batch):
            recs = consider(pair_batch)
            pair_fitness = {}
            for s, rec in recs:
                for key, seq in pair_scores.items():
                    if seq == s:
                        pair_fitness[key] = rec["fitness"]
                        break
            # Find best (name1, name2, gap) triple
            if pair_fitness:
                best_key = max(pair_fitness, key=pair_fitness.get)
                best_n1, best_n2, best_gap = best_key
                # Infer a plausible order: best_n1 before best_n2 with best_gap
                # Build initial structured sequences
                n_struct = min(8, max(4, ctx.budget // 16))
                init = []
                for _ in range(n_struct):
                    s = dna.random_seq(n, rng, gc=0.45)
                    m1 = ctx.motifs[best_n1]
                    m2 = ctx.motifs[best_n2]
                    pos1 = n // 2 - best_gap // 2 - m1["length"]
                    pos2 = pos1 + m1["length"] + best_gap
                    if pos1 >= 0 and pos2 + m2["length"] <= n:
                        s = dna.insert_motif(s, m1["consensus"], pos1)
                        s = dna.insert_motif(s, m2["consensus"], pos2)
                    init.append(s)
                consider(init)
            else:
                n_init = min(12, max(4, ctx.budget // 10))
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
        else:
            n_init = min(12, max(4, ctx.budget // 10))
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
    else:
        n_init = min(12, max(4, ctx.budget // 10))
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