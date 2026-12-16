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

    # phase 1: probe each motif in isolation to rank them by target fitness
    probe_results = []
    top_motifs = []
    probe_budget = ctx.budget // 3
    
    # Create a clean base sequence for consistent motif testing
    base_probe = dna.random_seq(n, rng, gc=0.5)
    base_probe = dna.repair_gc(base_probe, 0.45, rng, tolerance=0.03)
    consider([base_probe])
    
    # Test each motif individually
    for name in ctx.motifs:
        if ctx.remaining < probe_budget // 2:
            break
        m = ctx.motifs[name]
        pos = n // 2 - m["length"] // 2
        probe_seq = dna.insert_motif(base_probe, m["consensus"], pos)
        probe_seq = dna.repair_gc(probe_seq, 0.45, rng, tolerance=0.03)
        res = consider([probe_seq])
        if res:
            probe_results.append((name, res[0][1]["fitness"], res[0][1]["target"]))
    
    # Select top 3 motifs by target fitness
    probe_results.sort(key=lambda x: -x[1])
    top_motifs = [name for name, _, _ in probe_results[:3]]

    # phase 2: local search with motif-aware mutations
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
            if top_motifs:
                for _ in range(2):
                    name = rng.choice(top_motifs)
                    m = ctx.motifs[name]
                    sites = dna.find_sites(child, m["pwm"], 0.65)
                    if sites:
                        pos = sites[rng.randrange(len(sites))][0]
                    else:
                        pos = rng.randrange(0, max(1, n - m["length"]))
                    child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        results = consider(batch)
        if results:
            # Keep top candidates but penalize those with high off-target values
            scored = []
            for s, f in seen.items():
                off_t = seen.get("off_" + s, 0.0)  # placeholder logic
            # Instead, simply prune by fitness and keep top 6 to force diversity
            pool = sorted(seen.items(), key=lambda kv: -kv[1])[:6]
        if not results:
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq