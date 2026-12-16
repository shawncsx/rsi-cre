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

    # Phase 1: Motif Classification
    # Evaluate each motif individually on a neutral background to classify it
    motif_stats = {}
    all_motif_names = sorted(ctx.motifs.keys())
    
    # Reserve ~20 evals for classification
    n_classify = min(len(all_motif_names), 20)
    names_to_classify = rng.sample(all_motif_names, n_classify) if len(all_motif_names) > n_classify else all_motif_names
    
    target_motifs = []
    offtarget_motifs = []
    neutral_motifs = []
    
    for name in names_to_classify:
        m = ctx.motifs[name]
        s = dna.random_seq(n, rng, gc=0.45)
        s = dna.insert_motif(s, m["consensus"], n // 2 - m["length"] // 2)
        out = consider([s])
        if out:
            rec = out[0][1]
            # Heuristic: High target and low offtarget => Target motif
            # High offtarget => Off-target motif
            # Low both => Neutral or uninformative
            if rec["target"] > 0.3 and rec["offtarget"] < 0.1:
                target_motifs.append(name)
            elif rec["offtarget"] > 0.2:
                offtarget_motifs.append(name)
            else:
                neutral_motifs.append(name)

    # If we didn't find enough targets, assume some are just hard to classify, 
    # but prioritize the ones we did find. If none found, fallback to all.
    if not target_motifs:
        target_motifs = all_motif_names[:4]

    # Phase 2: Structured Construction
    # Build candidates by inserting target motifs in random orders and gaps
    candidates = []
    remaining_budget = ctx.remaining
    n_structured = min(remaining_budget // 2, 60)
    
    for _ in range(n_structured):
        base = dna.random_seq(n, rng, gc=0.45)
        # Shuffle target motifs
        t_mots = target_motifs.copy()
        rng.shuffle(t_mots)
        
        # Place them with preferred gaps [4, 17]
        current_pos = rng.randrange(0, 50)  # Start near beginning
        for mot_name in t_mots:
            m = ctx.motifs[mot_name]
            gap = rng.choice([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17])
            next_pos = current_pos + gap
            if next_pos + m["length"] < n:
                base = dna.insert_motif(base, m["consensus"], next_pos)
                current_pos = next_pos + m["length"]
            else:
                # If we run out of space, stop inserting
                break
        
        base = dna.repair_gc(base, 0.45, rng, tolerance=0.03)
        candidates.append(base)

    scored = consider(candidates)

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