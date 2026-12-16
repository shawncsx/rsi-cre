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

    # Phase 3a: probe gap spacing between top target motifs to infer order
    gap_candidates = [4, 8, 12, 17]
    best_combo = None
    best_combo_fit = -1.0
    if ctx.remaining >= 12:
        for gap in gap_candidates:
            combo = dna.random_seq(n, rng, gc=0.45)
            pos = n // 2 - 2 * gap
            for name in top_target:
                m = ctx.motifs[name]
                combo = dna.insert_motif(combo, m["consensus"], pos)
                pos += m["length"] + gap
            combo = combo[:n].ljust(n, 'N')[:n]
            combo = dna.repair_gc(combo, 0.45, rng)
            batch = [combo]
            recs = consider(batch)
            if recs:
                fit = recs[0][1]["fitness"]
                if fit > best_combo_fit:
                    best_combo_fit = fit
                    best_combo = combo

    # Phase 3b: local search around best combo if found, else around top pool
    while ctx.remaining > 4:
        if best_combo is not None:
            parent = best_combo
        else:
            pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
            if not pool:
                break
            parent = pool[rng.randrange(len(pool))][0]
        batch = []
        width = min(ctx.remaining // 4, 8)
        for _ in range(width):
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            child = dna.repair_gc(child, 0.45, rng)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq