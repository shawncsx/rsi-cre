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

    # phase 1: probe individual motifs to identify high-reward ones
    init = []
    n_init = min(48, max(8, ctx.budget // 4))
    for i in range(n_init):
        gc = 0.40 + 0.05 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        if i < len(ctx.motifs):
            name = sorted(ctx.motifs)[i]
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
    
    # Rank motifs by their standalone probe fitness
    motif_probe_fitness = {}
    for name in ctx.motifs:
        base_seq = dna.random_seq(n, rng, gc=0.45)
        probe = dna.insert_motif(base_seq, ctx.motifs[name]["consensus"], rng.randrange(0, n - ctx.motifs[name]["length"]))
        probe_out = consider([probe])
        if probe_out:
            motif_probe_fitness[name] = probe_out[0][1]["fitness"]
    
    # Select top 2 motifs and enforce ordered placement with preferred gaps
    ranked_motifs = sorted(motif_probe_fitness.items(), key=lambda x: -x[1])[:2]
    preferred_names = [name for name, _ in ranked_motifs] if ranked_motifs else sorted(ctx.motifs)[:2]
    
    # Phase 2: structured local search with ordered motif placement
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:6]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 12)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=1)
            
            # Enforce ordered motif placement if we have preferred motifs
            if len(preferred_names) >= 2 and rng.random() < 0.4:
                m1, m2 = ctx.motifs[preferred_names[0]], ctx.motifs[preferred_names[1]]
                gap = rng.choice([5, 10, 20])
                total_len = m1["length"] + gap + m2["length"]
                start_pos = rng.randrange(0, n - total_len)
                child = dna.insert_motif(child, m1["consensus"], start_pos)
                child = dna.insert_motif(child, m2["consensus"], start_pos + m1["length"] + gap)
            elif preferred_names and rng.random() < 0.3:
                name = preferred_names[0]
                child = dna.insert_motif(child, ctx.motifs[name]["consensus"], rng.randrange(0, n - ctx.motifs[name]["length"]))
            
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.02)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq