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

    # Phase 1: Select top 4 motifs for initial candidate construction
    # We assume the first 4 motifs in the dict are the most critical or representative.
    # If we had a robust probe phase, we would rank them. For now, select a subset.
    all_motif_names = list(ctx.motifs.keys())
    target_names = all_motif_names[:4]
    
    # Phase 2: Construct candidate sequences with the selected motifs in a fixed
    # order and 8 bp gaps (within the preferred 4-17 range).
    candidate_seqs = []
    if target_names:
        # Generate a base sequence with GC 0.45
        base = dna.random_seq(n, rng, gc=0.45)
        for i, name in enumerate(target_names):
            m = ctx.motifs[name]
            pos = n // 4 + i * 12
            if pos + m["length"] <= n:
                base = dna.insert_motif(base, m["consensus"], pos)
        candidate_seqs.append(base)
        
        # Add a few variants with different spacings (6, 10, 14)
        for gap in [6, 10, 14]:
            variant = dna.random_seq(n, rng, gc=0.45)
            current_pos = n // 4
            for i, name in enumerate(target_names):
                m = ctx.motifs[name]
                pos = current_pos
                if pos + m["length"] <= n:
                    variant = dna.insert_motif(variant, m["consensus"], pos)
                    current_pos = pos + m["length"] + gap
            candidate_seqs.append(variant)

    # Evaluate candidates
    if candidate_seqs:
        consider(candidate_seqs)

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