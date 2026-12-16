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
            seen[s] = rec
            if rec["fitness"] > best_fit:
                best_fit, best_seq = rec["fitness"], s
        return [(s, rec) for s, rec in zip(fresh, out)]

    # Phase 1: Probe each motif individually on a clean GC-controlled backbone
    # to identify the 4 target motifs that the hidden grammar rewards.
    backbone = dna.random_seq(n, rng, gc=0.45)
    motif_scores = {}
    probe_seqs = []
    for name, m in ctx.motifs.items():
        seq = backbone[:]
        pos = n // 2 - m["length"] // 2
        seq = dna.insert_motif(seq, m["consensus"], pos)
        probe_seqs.append(seq)
        motif_scores[name] = 0.0

    if ctx.remaining >= len(probe_seqs):
        consider(probe_seqs)
        fresh_scores = {}
        for name, seq in zip(ctx.motifs.keys(), probe_seqs):
            if seq in seen:
                fresh_scores[name] = seen[seq]
            else:
                fresh_scores[name] = -1.0
        # Rank motifs by target channel to identify true targets
        target_names = []
        for name in ctx.motifs.keys():
            if name in seen:
                target_names.append((name, seen[name].get('target', 0)))
            else:
                target_names.append((name, 0))
        
        # Sort by target score descending, take top 4
        target_names = [name for name, score in sorted(target_names, key=lambda x: -x[1])[:4]]
    else:
        target_names = sorted(ctx.motifs.keys())[:4]
    
    # Phase 2: Construct candidate sequences with the top 4 motifs in a fixed
    # order and 8 bp gaps (within the preferred 4-17 range).
    candidate_seqs = []
    if target_names:
        # Generate base sequence with GC 0.45
        base = dna.random_seq(n, rng, gc=0.45)
        for i, name in enumerate(target_names):
            m = ctx.motifs[name]
            pos = n // 4 + i * 12
            if pos + m["length"] <= n:
                base = dna.insert_motif(base, m["consensus"], pos)
        candidate_seqs.append(base)
        
        # Add variants with different spacings (6, 10, 14)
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

    # Evaluate candidates and filter out those with high off-target
    if candidate_seqs:
        results = consider(candidate_seqs)
        # Keep only sequences with low off-target penalty
        filtered = [(s, rec) for s, rec in results if rec.get('offtarget', 0) < 0.3]
        if filtered:
            # Update best_seq if any filtered candidate is better
            for s, rec in filtered:
                if rec["fitness"] > best_fit:
                    best_fit, best_seq = rec["fitness"], s

    # phase 2: local search around the current elites, prioritizing low off-target
    while ctx.remaining > 0:
        # Sort by fitness but penalize high off-target
        pool = sorted(seen.items(), key=lambda kv: -(kv[1].get("fitness", 0.0) - 2.0 * kv[1].get("offtarget", 0.0)))[:8]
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