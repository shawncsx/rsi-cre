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

    # phase 1: probe individual motifs to identify useful ones
    init = []
    n_init = min(48, max(8, ctx.budget // 3))
    
    # First, probe each motif in isolation on a neutral background
    motif_probes = []
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        s = dna.random_seq(n, rng, gc=0.45)
        pos = n // 2
        if pos + m["length"] <= n:
            s = dna.insert_motif(s, m["consensus"], pos)
        motif_probes.append((name, s))
    
    # Evaluate these probes
    probe_results = consider([s for _, s in motif_probes])
    
    # Identify which motifs have positive target contribution
    useful_motifs = []
    baseline_fitness = -1.0
    if probe_results:
        baseline_fitness = probe_results[0][1]["fitness"]
        for name, (res_seq, res_rec) in zip([_[0] for _ in motif_probes], probe_results):
            if res_rec["target"] > baseline_fitness * 0.1:  # heuristic threshold
                useful_motifs.append(name)
    
    # Now sample sequences using only useful motifs
    for i in range(n_init - len(motif_probes)):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        if useful_motifs:
            for _ in range(rng.randrange(1, 3)):
                name = rng.choice(useful_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                s = dna.insert_motif(s, m["consensus"], pos)
        else:
            for _ in range(rng.randrange(0, 2)):
                name = rng.choice(sorted(ctx.motifs))
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                s = dna.insert_motif(s, m["consensus"], pos)
        init.append(s)
    scored = consider(init)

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