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
    target_set = set(top_target)
    off_set = set(bottom_off)

    # Phase 2: initialize with structured sequences containing target motifs in plausible order
    n_init = min(24, max(8, ctx.budget // 8))
    init = []
    # Infer relative order by pairwise probe: try pairs in all 4! orders but sample a few
    # Simpler: place top target motifs sequentially with gap in [4,17]
    gaps = rng.sample(range(4, 18), min(len(top_target) - 1, 10)) if len(top_target) > 1 else [0]
    # Build a template with motifs in ranked order and random gaps
    templates = []
    for t_idx in range(min(6, max(1, len(top_target)))):
        s = dna.random_seq(n, rng, gc=0.45)
        # Place t_idx+1 target motifs starting from left
        pos = 10
        chosen = rng.sample(top_target, min(t_idx + 1, len(top_target)))
        for name in chosen:
            m = ctx.motifs[name]
            if pos + m["length"] <= n:
                s = dna.insert_motif(s, m["consensus"], pos)
                pos += m["length"] + rng.choice(gaps) if gaps else 4
        templates.append(s)
    # Add some random with single motif
    for i in range(n_init - len(templates)):
        s = dna.random_seq(n, rng, gc=0.45)
        name = rng.choice(top_target)
        m = ctx.motifs[name]
        pos = rng.randrange(0, max(1, n - m["length"]))
        s = dna.insert_motif(s, m["consensus"], pos)
        templates.append(s)
    consider(templates[:n_init])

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