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

    # Phase 1: probe motifs individually to infer assay signal
    # Create a base sequence and test each motif insertion
    base_seq = dna.random_seq(n, ctx.rng, gc=0.45)
    base_rec = ctx.evaluate([base_seq])
    seen[base_seq] = base_rec[0]["fitness"]
    base_fit = base_rec[0]["fitness"]
    
    motif_scores = {}
    # Limit motif probing to top 2-3 candidates or check budget
    if ctx.remaining > 2:
        for name, m in list(ctx.motifs.items())[:2]:
            probe_pos = n // 4
            probe_seq = dna.insert_motif(base_seq, m["consensus"], probe_pos)
            if probe_seq not in seen:
                probe_recs = ctx.evaluate([probe_seq])
                seen[probe_seq] = probe_recs[0]["fitness"]
                motif_scores[name] = probe_recs[0]["fitness"] - base_fit
    
    # Phase 2: guided local search using motif signals with spacing inference
    if motif_scores:
        preferred_motifs = [name for name, score in motif_scores.items() if score > 0]
        if not preferred_motifs:
            top_motifs = sorted(motif_scores.items(), key=lambda x: -x[1])[:3]
            preferred_motifs = [name for name, _ in top_motifs]
    else:
        preferred_motifs = list(ctx.motifs.keys())[:2]
    
    # Probe multiple positions for each preferred motif to infer optimal spacing
    motif_position_scores = {name: {} for name in preferred_motifs}
    for name in preferred_motifs:
        m = ctx.motifs[name]
        for frac in [0.25, 0.5, 0.75]:
            pos = int(n * frac)
            probe_seq = dna.insert_motif(base_seq, m["consensus"], pos)
            if probe_seq not in seen:
                probe_rec = ctx.evaluate([probe_seq])
                seen[probe_seq] = probe_rec[0]["fitness"]
                motif_position_scores[name][pos] = probe_rec[0]["fitness"] - base_fit
    
    # Determine optimal relative ordering based on position scores
    ordered_motifs = []
    if ctx.remaining > 1:
        for name in preferred_motifs:
            if motif_position_scores[name]:
                best_pos = max(motif_position_scores[name], key=motif_position_scores[name].get)
                ordered_motifs.append((name, best_pos))
    
    # Generate initial candidates respecting inferred spacing and order
    init = []
    # Reduce n_init to ensure we don't exceed budget immediately
    n_init = min(12, max(4, ctx.remaining // 4))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        # Insert motifs in inferred order with preferred positions
        for name, preferred_pos in ordered_motifs:
            if name not in [om[0] for om in ordered_motifs[:ordered_motifs.index((name, preferred_pos))]]:
                m = ctx.motifs[name]
                pos = max(0, min(n - m["length"], preferred_pos + rng.randint(-20, 20)))
                s = dna.insert_motif(s, m["consensus"], pos)
        init.append(s)
    scored = consider(init)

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