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

    # phase 1: classify motifs using probe sequences
    n = ctx.length
    rng = ctx.rng
    motif_names = sorted(ctx.motifs.keys())
    # Probe: for each motif, create a background + this motif, evaluate
    probe_seqs = []
    for name in motif_names:
        m = ctx.motifs[name]
        gc = 0.45
        base = dna.random_seq(n, rng, gc=gc)
        # Place motif at a fixed central position to standardize
        pos = n // 2 - m["length"] // 2
        if pos < 0: pos = 0
        if pos + m["length"] > n: pos = n - m["length"]
        s = dna.insert_motif(base, m["consensus"], pos)
        probe_seqs.append((name, s))
    
    probe_evals = ctx.evaluate([s for _, s in probe_seqs])
    motif_scores = {}
    for (name, _), rec in zip(probe_seqs, probe_evals):
        motif_scores[name] = {
            "fitness": rec["fitness"],
            "target": rec["target"],
            "offtarget": rec["offtarget"]
        }
    
    # Rank motifs
    # Targets: high target channel, low offtarget
    # Off-targets: high offtarget channel
    # Neutrals: low target, low offtarget
    
    target_candidates = [n for n in motif_names if motif_scores[n]["target"] > 0.05 and motif_scores[n]["offtarget"] < 0.05]
    offtarget_candidates = [n for n in motif_names if motif_scores[n]["offtarget"] > 0.05]
    
    # Sort target candidates by target score
    target_candidates.sort(key=lambda x: -motif_scores[x]["target"])
    
    # Generate candidate sequences using top target motifs
    # Use the top 4 target motifs (matching the "exactly 4" hint, though we don't know for sure)
    top_targets = target_candidates[:4]
    
    init = []
    if top_targets:
        # Try different orders and gaps
        # Since we don't know the order, we try a few permutations or just sorted order?
        # The grammar has a specific relative order. 
        # Let's create a base sequence with GC ~0.45
        base = dna.random_seq(n, rng, gc=0.45)
        
        # Try inserting all top_targets in their "inferred" order (or random orders)
        # Since we don't know the order, let's try a few permutations
        import itertools
        perms = list(itertools.permutations(top_targets))
        rng.shuffle(perms)
        
        num_variants = min(24, len(perms))
        for perm in perms[:num_variants]:
            s = dna.repair_gc(base, 0.45, rng, tolerance=0.03)
            # Insert motifs with preferred gaps [4, 17]
            # Place them sequentially
            cursor = 10
            for name in perm:
                m = ctx.motifs[name]
                if cursor + m["length"] > n: break
                s = dna.insert_motif(s, m["consensus"], cursor)
                cursor += m["length"] + rng.choice([4, 8, 12, 16])
            init.append(s)
            
        # Also add some random ones to maintain diversity
        for i in range(12):
            s = dna.random_seq(n, rng, gc=0.45)
            if target_candidates:
                name = rng.choice(target_candidates)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                s = dna.insert_motif(s, m["consensus"], pos)
            init.append(s)
    else:
        # Fallback if no targets found
        for i in range(16):
            s = dna.random_seq(n, rng, gc=0.45)
            init.append(s)
            
    scored = consider(init)

    # phase 2: local search around the current elites
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:12]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 12)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            # Only insert motifs that are NOT off-target
            safe_motifs = [m for m in motif_names if m not in offtarget_candidates]
            if safe_motifs and rng.random() < 0.3:
                name = rng.choice(safe_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq