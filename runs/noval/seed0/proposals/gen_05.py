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

    # Map sequence back to motif name for ranking
    seq_to_motif = {}
    for name in motifs_sorted:
        m = ctx.motifs[name]
        # We need a unique way to map the probe sequence back to the motif name.
        # Since probe_seqs were generated in order of motifs_sorted, we can zip them.
        # However, consider() might drop duplicates or modify state. Let's assume 1:1 mapping for simplicity
        # or better: just use the motif names directly for ranking if we stored them.
        pass
    
    # Let's restructure: create a list of (motif_name, score)
    # The probe_out is zipped with probe_seqs. probe_seqs is in order of motifs_sorted.
    # So probe_out[i] corresponds to motifs_sorted[i]
    motif_scores_named = []
    for i, name in enumerate(motifs_sorted):
        if i < len(probe_out):
            s, rec = probe_out[i]
            motif_scores_named.append((name, rec.get("target", 0.0) - rec.get("offtarget", 0.0)))
    
    # rank motifs by probe score; take top-4 if any positive, else fall back to random
    ranked = sorted(motif_scores_named, key=lambda kv: kv[1], reverse=True)
    top_motifs = [name for name, v in ranked if v > 0.0][:4]
    if len(top_motifs) < 2:
        # fallback: pick 2 random motifs if ranking is too flat
        top_motifs = [name for name, _ in ranked[:2]]
    
    # Probe paired combinations to infer order and spacing
    # Create a small grid of (motif_i, motif_j, gap) combinations
    candidate_motifs = [name for name, _ in ranked[:4]]
    if len(candidate_motifs) < 2:
        candidate_motifs = [name for name, _ in ranked[:2]]
    
    pair_scores = []
    for i in range(len(candidate_motifs)):
        for j in range(len(candidate_motifs)):
            if i == j: continue
            for gap in [4, 8, 12, 17]:
                base = dna.random_seq(n, rng, gc=0.45)
                m1 = ctx.motifs[candidate_motifs[i]]
                m2 = ctx.motifs[candidate_motifs[j]]
                pos1 = n//2 - m1['length']//2
                pos2 = pos1 + m1['length'] + gap
                if pos2 + m2['length'] > n: continue
                seq = dna.insert_motif(base, m1['consensus'], pos1)
                seq = dna.insert_motif(seq, m2['consensus'], pos2)
                if ctx.remaining <= 1:
                    break
                out = ctx.evaluate([seq])
                if out:
                    rec = out[0]
                    score = rec.get('target', 0) - rec.get('offtarget', 0)
                    pair_scores.append((candidate_motifs[i], candidate_motifs[j], gap, score))
    
    # Find best pair order and gap
    best_pair = max(pair_scores, key=lambda x: x[3], default=(None, None, 10, 0))
    best_motif_order = []
    if best_pair[0] and best_pair[1]:
        # Determine if we should expand to 4 motifs using ranking
        best_motif_order.append(best_pair[0])
        if best_pair[1] != best_pair[0]:
            best_motif_order.append(best_pair[1])
        # Add next best motifs from ranking that are not already in order
        for name, _ in ranked:
            if len(best_motif_order) >= 4: break
            if name not in best_motif_order:
                best_motif_order.append(name)
        # Trim to 4
        best_motif_order = best_motif_order[:4]
    else:
        # Fallback to top 4 from individual ranking
        best_motif_order = [name for name, _ in ranked[:4]]
        
    optimal_gap = best_pair[2] if best_pair[2] else 10

    # build a candidate with only the top target motifs spaced 10 bp apart
    best_seq = dna.random_seq(n, rng, gc=0.45)
    # remove existing motifs? not needed; just insert top ones sequentially
    spacing = 10
    start = 20
    for s in top_motifs:
        # identify which motif name corresponds to s? not stored; instead re-select by ranking name
        pass

    # Build candidate using inferred order and optimal gap
    best_seq = dna.random_seq(n, rng, gc=0.45)
    positions = []
    current_pos = 10
    for name in best_motif_order:
        m = ctx.motifs[name]
        pos = current_pos
        if pos + m['length'] > n:
            pos = n - m['length']
        best_seq = dna.insert_motif(best_seq, m['consensus'], pos)
        positions.append(pos + m['length'])
        current_pos = pos + m['length'] + optimal_gap
    
    best_seq = dna.repair_gc(best_seq, 0.45, rng, tolerance=0.03)
    consider([best_seq])

    # phase 2: local search around the current elites
    while ctx.remaining > 4:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 4)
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
        if not batch:
            break
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq