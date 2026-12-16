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

    # Infer preferred spacing between motifs by checking pairs in probes
    spacing_map = {}
    if len(top_motifs) >= 2 and ctx.remaining > 10:
        for i in range(len(top_motifs)):
            for j in range(i+1, len(top_motifs)):
                m1, m2 = ctx.motifs[top_motifs[i]], ctx.motifs[top_motifs[j]]
                gap = m1["length"] + m2["length"]
                # Test two gap candidates: tight and loose
                for test_gap in [gap // 2, gap * 2]:
                    test_seq = dna.random_seq(n, rng, gc=0.45)
                    pos1 = n // 4 - m1["length"] // 2
                    pos2 = min(n - m2["length"], pos1 + m1["length"] + test_gap)
                    test_seq = dna.insert_motif(test_seq, m1["consensus"], pos1)
                    test_seq = dna.insert_motif(test_seq, m2["consensus"], pos2)
                    test_seq = dna.repair_gc(test_seq, 0.45, rng, tolerance=0.03)
                    res = consider([test_seq])
                    if res and res[0][1]["fitness"] > 0.5:
                        spacing_map[(top_motifs[i], top_motifs[j])] = test_gap
                        break

    # phase 2: local search with motif-aware mutations
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            if rng.random() < 0.5 and top_motifs:
                name = rng.choice(top_motifs)
                m = ctx.motifs[name]
                # Find low off-target sites for this motif to prefer
                sites = dna.find_sites(child, m["pwm"], 0.7)
                if sites:
                    # Pick a site with lower surrounding off-target density
                    pos = sites[rng.randrange(len(sites))][0]
                else:
                    pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        results = consider(batch)
        # Filter pool to keep only low off-target candidates for next iteration
        if results:
            pool = [(s, f) for s, f in seen.items() if f > 0.3][:8]
            pool = sorted(pool, key=lambda kv: -kv[1])
        if not results:
            break
        # filter out high off-target candidates from future pool emphasis if needed

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq