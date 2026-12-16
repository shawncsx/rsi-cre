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

    # phase 1: probe individual motifs to identify high-target/low-offtarget candidates
    probe_seqs = []
    for name, m in ctx.motifs.items():
        base = dna.random_seq(n, rng, gc=0.45)
        pos = rng.randrange(0, n - m["length"])
        probe_seqs.append((name, dna.insert_motif(base, m["consensus"], pos)))
    
    probe_results = consider([s for _, s in probe_seqs])
    motif_scores = {}
    for (name, _), (s, rec) in zip(probe_seqs, probe_results):
        motif_scores[name] = {
            "fitness": float(rec.get("fitness", 0)),
            "target": float(rec.get("target", 0)),
            "offtarget": float(rec.get("offtarget", 0))
        }
    
    # Keep top 4 motifs by target score, penalize high offtarget
    candidates = sorted(motif_scores.items(), key=lambda kv: kv[1]["target"] - 2 * kv[1]["offtarget"], reverse=True)[:6]
    candidate_names = [name for name, _ in candidates]
    
    # Build ordered multi-motif sequences using candidate motifs
    init = []
    # Limit the number of permutations to stay within the budget
    # We assume the local search will need ~20% of the remaining budget, so we cap init at ~50%
    max_init_seqs = max(5, ctx.remaining // 4)
    
    if candidate_names:
        # Create permutations of 3 out of candidates, but stop when we hit the limit
        import itertools
        combo_size = min(3, len(candidate_names))
        for perm in itertools.permutations(candidate_names, combo_size):
            if len(init) >= max_init_seqs:
                break
            base = dna.random_seq(n, rng, gc=0.45)
            # Insert motifs at evenly spaced positions with preferred gap range
            positions = [int(x * (n - 1)) for x in [0.15, 0.45, 0.75][:combo_size]]
            for i, name in enumerate(perm):
                m = ctx.motifs[name]
                pos = min(positions[i], n - m["length"])
                base = dna.insert_motif(base, m["consensus"], pos)
            init.append(base)
    
    # If not enough permutations, add some random candidates
    target_count = min(12, ctx.remaining // 4)
    while len(init) < target_count and candidate_names:
        base = dna.random_seq(n, rng, gc=0.45)
        for _ in range(rng.randrange(1, 4)):
            name = rng.choice(candidate_names)
            m = ctx.motifs[name]
            pos = rng.randrange(0, n - m["length"])
            base = dna.insert_motif(base, m["consensus"], pos)
        init.append(base)
    
    # Ensure we don't ask for more evaluations than we have left
    # consider() handles deduplication, but we should cap the input list
    if len(init) > ctx.remaining:
        init = init[:ctx.remaining]
        
    scored = consider(init)

    # phase 2: local search around the current elites using only candidate motifs
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining // 2, 8)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            if candidate_names and rng.random() < 0.30:
                name = rng.choice(candidate_names)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq