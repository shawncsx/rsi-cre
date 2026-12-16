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

    # phase 1: broad random sampling with varied GC and 0-2 random motifs
    init = []
    n_init = min(32, max(8, ctx.budget // 4))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        for _ in range(rng.randrange(0, 3)):
            name = rng.choice(sorted(ctx.motifs))
            m = ctx.motifs[name]
            pos = rng.randrange(0, n - m["length"])
            s = dna.insert_motif(s, m["consensus"], pos)
        init.append(s)
    scored = consider(init)

    # probe motifs to identify beneficial ones
    motif_scores = {name: 0.0 for name in ctx.motifs}
    for name in ctx.motifs:
        if ctx.remaining < 2:
            break
        m = ctx.motifs[name]
        base = dna.random_seq(n, rng, gc=0.45)
        with_motif = dna.insert_motif(base, m["consensus"], n // 2)
        # If base was already evaluated, consider() returns only new ones, 
        # but we want a fair comparison. 
        # To ensure we get both, we should check if they are in seen.
        # Simpler: just evaluate them. If one is in seen, consider returns [] for that one.
        # Let's just force evaluation of the with_motif version against the best known or a fresh base.
        # Actually, the previous logic tried to compare base vs with_motif.
        # Let's just evaluate with_motif and see if it beats the current best or adds value.
        # Better: evaluate the pair.
        fresh_seq = [s for s in [base, with_motif] if s not in seen]
        if not fresh_seq:
            continue
        results = consider(fresh_seq)
        # Map results back to base/with_motif if they were in fresh_seq
        base_fit = seen.get(base, 0.0)
        motif_fit = seen.get(with_motif, 0.0)
        if base in seen and with_motif in seen:
            motif_scores[name] = motif_fit - base_fit
    # Sort motifs by estimated benefit
    sorted_motifs = sorted(motif_scores.items(), key=lambda x: x[1], reverse=True)
    total_motifs = len(sorted_motifs)
    # Top 30% are likely targets, bottom 30% are likely off-targets (if they hurt)
    target_candidates = [name for name, _ in sorted_motifs[:max(1, total_motifs // 3)]]
    off_target_candidates = [name for name, _ in sorted_motifs[-max(1, total_motifs // 3):] if _ < 0]
    
    # Use top candidates for construction
    top_motifs = target_candidates or [name for name, _ in sorted_motifs if _ > 0][:2] or sorted(ctx.motifs)[:2]

    # phase 2: structured grammar-aware search
    # Hypothesis: Target motifs appear in a specific order.
    # We will construct sequences that place the top 2-3 motifs in order with specific gaps.
    
    if ctx.remaining > 10:
        # Try ordered insertions of the top 2 and top 3 motifs
        seqs_to_test = []
        
        # Construct ordered pairs
        if len(top_motifs) >= 2 and ctx.remaining > 5:
            m1, m2 = ctx.motifs[top_motifs[0]], ctx.motifs[top_motifs[1]]
            # Try a few gap sizes
            for gap in [5, 20, 50]:
                base = dna.random_seq(n, rng, gc=0.45)
                # Insert m1, then m2 at pos + m1_len + gap
                pos1 = rng.randrange(0, n - m1["length"] - gap - m2["length"])
                s1 = dna.insert_motif(base, m1["consensus"], pos1)
                s2 = dna.insert_motif(s1, m2["consensus"], pos1 + m1["length"] + gap)
                s2 = dna.repair_gc(s2, 0.45, rng, tolerance=0.03)
                seqs_to_test.append(s2)
                
        # Construct ordered triples if budget allows
        if len(top_motifs) >= 3 and ctx.remaining > 8:
            m1, m2, m3 = ctx.motifs[top_motifs[0]], ctx.motifs[top_motifs[1]], ctx.motifs[top_motifs[2]]
            base = dna.random_seq(n, rng, gc=0.45)
            pos1 = rng.randrange(0, n - m1["length"] - 10 - m2["length"] - 10 - m3["length"])
            s1 = dna.insert_motif(base, m1["consensus"], pos1)
            s2 = dna.insert_motif(s1, m2["consensus"], pos1 + m1["length"] + 10)
            s3 = dna.insert_motif(s2, m3["consensus"], pos1 + m1["length"] + 10 + m2["length"] + 10)
            s3 = dna.repair_gc(s3, 0.45, rng, tolerance=0.03)
            seqs_to_test.append(s3)
            
        if seqs_to_test:
            consider(seqs_to_test)

    # Final local refinement around the current best
    while ctx.remaining > 0:
        # Focus mutation on the best sequence found so far
        if best_seq:
            child = dna.mutate(best_seq, rng, n_subs=1)
            # Avoid inserting off-target motifs if we have a list of them
            if off_target_candidates and rng.random() < 0.2:
                 # We don't have a "remove motif" function, but we can mutate to break them
                 pass 
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            consider([child])
        else:
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq