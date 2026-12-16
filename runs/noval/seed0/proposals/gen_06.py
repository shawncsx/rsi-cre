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

    # probe each motif once on a neutral backbone to identify target motifs
    motifs_sorted = sorted(ctx.motifs)
    probe_seqs = []
    for name in motifs_sorted:
        m = ctx.motifs[name]
        pos = n // 2
        base = dna.random_seq(n, rng, gc=0.45)
        base = dna.insert_motif(base, m["consensus"], pos)
        probe_seqs.append(base)
    probe_out = consider(probe_seqs)
    motif_scores = {}
    for s, rec in probe_out:
        # rec includes target, offtarget; use target-offtarget as motif score
        motif_scores[s] = rec.get("target", 0.0) - rec.get("offtarget", 0.0)

    # rank motifs by probe score; take top-4 if any positive, else fall back to random
    ranked = sorted(motif_scores.items(), key=lambda kv: kv[1], reverse=True)
    top_motifs = [s for s, v in ranked if v > 0.0][:4]
    if len(top_motifs) < 4:
        # Fill remaining slots with next best positive or top available
        for s, v in ranked:
            if s not in top_motifs and v > 0.0:
                top_motifs.append(s)
            if len(top_motifs) >= 4:
                break
    if len(top_motifs) < 2:
        # fallback: pick 2 random motifs if ranking is too flat
        top_motifs = [s for s, _ in ranked[:2]]

    # build a candidate with only the top target motifs spaced 10 bp apart
    best_seq = dna.random_seq(n, rng, gc=0.45)
    # remove existing motifs? not needed; just insert top ones sequentially
    spacing = 10
    start = 20
    for s in top_motifs:
        # identify which motif name corresponds to s? not stored; instead re-select by ranking name
        pass

    # Use ranking names instead of sequences:
    ranked_names = [name for name in motifs_sorted if name in top_motifs]
    # if not enough, pad with next positive
    idx = 0
    for name in motifs_sorted:
        if len(ranked_names) >= 4:
            break
        if name in top_motifs and name not in ranked_names:
            ranked_names.append(name)

    for i, name in enumerate(ranked_names):
        m = ctx.motifs[name]
        pos = start + i * spacing
        best_seq = dna.insert_motif(best_seq, m["consensus"], pos)
    
    # Actively remove high-scoring off-target motifs if present
    offtarget_mats = [s for s, v in ranked if v < -0.1][:3]
    for s in offtarget_mats:
        # Find which motif name this sequence corresponds to and try to avoid it
        # We don't have a direct reverse map from seq to name easily here without more work,
        # but we can just ensure we didn't insert them in ranked_names (which we didn't).
        pass
    
    best_seq = dna.repair_gc(best_seq, 0.45, rng, tolerance=0.03)
    consider([best_seq])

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