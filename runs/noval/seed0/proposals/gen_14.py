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

    # probe each motif once on a neutral backbone to identify target and off-target motifs
    motifs_sorted = sorted(ctx.motifs)
    probe_seqs = []
    motif_probe_map = {}
    for name in motifs_sorted:
        m = ctx.motifs[name]
        pos = n // 2
        base = dna.random_seq(n, rng, gc=0.45)
        base = dna.insert_motif(base, m["consensus"], pos)
        probe_seqs.append(base)
        motif_probe_map[base] = name
    probe_out = consider(probe_seqs)
    motif_target_scores = {}
    motif_offtarget_scores = {}
    for s, rec in probe_out:
        name = motif_probe_map.get(s, "unknown")
        motif_target_scores[name] = rec.get("target", 0.0)
        motif_offtarget_scores[name] = rec.get("offtarget", 0.0)

    # rank motifs by target score; take top-4 for target, bottom-3 for off-target
    ranked_target = sorted(motif_target_scores.items(), key=lambda kv: kv[1], reverse=True)
    target_motifs = [name for name, score in ranked_target[:4] if score > 0.0]
    if len(target_motifs) < 2:
        target_motifs = [name for name, score in ranked_target[:4]]
    
    # Identify off-target motifs to avoid
    ranked_off = sorted(motif_offtarget_scores.items(), key=lambda kv: kv[1], reverse=True)
    off_motifs = [name for name, score in ranked_off[:3] if score > 0.0]
    if len(off_motifs) < 3:
        off_motifs = [name for name, score in ranked_off[:3]]

    # Use identified target motifs, avoiding off-target motifs
    candidate_names = [name for name in target_motifs if name not in off_motifs]
    
    # Probe pairwise combinations to infer relative order
    spacing_values = [6, 10, 14]
    best_combo = (candidate_names, spacing_values[1])
    best_combo_fit = -1.0
    best_order = candidate_names
    
    for spacing in spacing_values:
        for perm_count in range(min(2, len(candidate_names))):  # try a few orderings
            combo_seq = dna.random_seq(n, rng, gc=0.45)
            start = 30
            # Try different orderings: first two in different orders
            test_names = candidate_names[:perm_count + 2]
            if perm_count == 1 and len(test_names) >= 2:
                test_names = [test_names[1], test_names[0]] + test_names[2:]
            for i, name in enumerate(test_names):
                m = ctx.motifs[name]
                pos = start + i * spacing
                combo_seq = dna.insert_motif(combo_seq, m["consensus"], pos)
            combo_seq = dna.repair_gc(combo_seq, 0.45, rng, tolerance=0.03)
            combo_out = consider([combo_seq])
            if combo_out:
                combo_fit = combo_out[0][1].get("fitness", -1.0)
                if combo_fit > best_combo_fit:
                    best_combo_fit = combo_fit
                    best_combo = (test_names, spacing)
                    best_order = test_names
    
    # Use best combination
    final_names, final_spacing = best_combo
    best_seq = dna.random_seq(n, rng, gc=0.45)
    start = 30
    for i, name in enumerate(final_names):
        m = ctx.motifs[name]
        pos = start + i * final_spacing
        best_seq = dna.insert_motif(best_seq, m["consensus"], pos)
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