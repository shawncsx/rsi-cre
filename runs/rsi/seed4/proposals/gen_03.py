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

    # phase 1: probe each motif in isolation, record channel values
    motif_channels = {}
    probe_batch = []
    for name in ctx.motifs:
        m = ctx.motifs[name]
        s = dna.random_seq(n, rng, gc=0.45)
        pos = n // 2 - m["length"] // 2
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_batch.append((name, s))

    if probe_batch and ctx.remaining >= len(probe_batch):
        fresh = [s for _, s in probe_batch]
        out = ctx.evaluate(fresh)
        for (name, s), rec in zip(probe_batch, out):
            seen[s] = rec["fitness"]
            motif_channels[name] = {
                "target": rec["target"],
                "offtarget": rec["offtarget"],
                "penalty": rec["penalty"],
                "fitness": rec["fitness"],
            }
            if rec["fitness"] > best_fit:
                best_fit, best_seq = rec["fitness"], s
        # Baseline: evaluate a plain random sequence to get neutral channels
        base_s = dna.random_seq(n, rng, gc=0.45)
        base_out = ctx.evaluate([base_s])
        base_target = base_out[0]["target"]
        base_off = base_out[0]["offtarget"]
        # Classify motifs
        good_motifs = []
        bad_motifs = []
        for name, ch in motif_channels.items():
            if ch["target"] > base_target + 0.02:
                good_motifs.append(name)
            if ch["offtarget"] > base_off + 0.02:
                bad_motifs.append(name)
    # Alternative Phase 1: Just do the original random sampling but fewer.
    n_init = min(16, max(4, ctx.budget // 10))
    init = []
    for i in range(n_init):
        s = dna.random_seq(n, rng, gc=0.45)
        init.append(s)
    consider(init)

    # phase 2: local search with motif bias
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            # Randomly insert a motif to explore motif space
            if rng.random() < 0.3:
                name = rng.choice(list(ctx.motifs.keys()))
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq