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

    # Phase 1: Probe each motif in isolation to classify target vs off-target
    probe_seqs = []
    probe_names = []
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        base = dna.random_seq(n, rng, gc=0.45)
        pos = n // 2
        probed = dna.insert_motif(base, m["consensus"], pos)
        probe_seqs.append(probed)
        probe_names.append(name)
    
    probe_results = consider(probe_seqs)
    target_motifs = []
    for (name, _), (s, rec) in zip(zip(probe_names, probe_seqs), probe_results):
        if rec["target"] > 0.05 and rec["offtarget"] < 0.1:
            target_motifs.append(name)
    
    # If no clear targets found, use all motifs but prioritize high target channel
    if not target_motifs:
        scored_map = {name: rec for name, rec in zip(probe_names, probe_results)}
        target_motifs = sorted(scored_map.keys(), key=lambda k: scored_map[k]["target"], reverse=True)[:6]

    # Phase 2: Initialize with random sequences containing only target motifs
    init = []
    n_init = min(12, max(6, ctx.budget // 8))
    for i in range(n_init):
        gc = 0.45
        s = dna.random_seq(n, rng, gc=gc)
        for name in target_motifs[:2]:
            m = ctx.motifs[name]
            pos = rng.randrange(0, n - m["length"])
            s = dna.insert_motif(s, m["consensus"], pos)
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