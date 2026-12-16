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
        for s, fit in zip(fresh, out):
            seen[s] = fit
            if fit > best_fit:
                best_fit, best_seq = fit, s
        return [(s, fit) for s, fit in zip(fresh, out)]

    # phase 1: probe individual motifs to classify target vs off-target
    motif_scores = {name: {"target": 0.0, "offtarget": 0.0} for name in ctx.motifs}
    probe_batch = []
    for name in ctx.motifs:
        m = ctx.motifs[name]
        # Create a sequence with only this motif
        s = dna.random_seq(n, rng, gc=0.45)
        pos = n // 2 - m["length"] // 2
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_batch.append(s)
        
    recs = []
    if probe_batch and ctx.remaining >= len(probe_batch):
        recs = consider(probe_batch) or []

    # Phase 1.5: Infer motif roles from probe_batch
    inferred_target_motifs = []
    if probe_batch and recs:
        # Map probe sequences to motifs by matching consensus substrings
        for s, fit in zip(probe_batch, recs):
            # Find which motif was inserted into s by checking consensus presence
            inserted_name = None
            for name, m in ctx.motifs.items():
                if m["consensus"] in s:
                    inserted_name = name
                    break
            if inserted_name and fit > 0.4:
                inferred_target_motifs.append(inserted_name)
                
    # If no strong inference, fallback to random selection
    if not inferred_target_motifs:
        inferred_target_motifs = list(ctx.motifs.keys())

    # Phase 2: Local search biased toward inferred targets
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 8)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            # Insert only inferred target motifs to maximize target channel
            if inferred_target_motifs and rng.random() < 0.6:
                name = rng.choice(inferred_target_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break
        # stop if we've spent all budget
        if ctx.remaining <= 0:
            break
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            # Insert only inferred target motifs to maximize target channel
            if inferred_target_motifs and rng.random() < 0.6:
                name = rng.choice(inferred_target_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break
        # stop if we've spent all budget
        if ctx.remaining <= 0:
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq