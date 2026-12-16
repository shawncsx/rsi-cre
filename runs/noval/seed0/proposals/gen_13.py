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
    for name in motifs_sorted:
        m = ctx.motifs[name]
        pos = n // 2
        base = dna.random_seq(n, rng, gc=0.45)
        base = dna.insert_motif(base, m["consensus"], pos)
        probe_seqs.append(base)
    probe_out = consider(probe_seqs)
    motif_target_scores = {}
    motif_offtarget_scores = {}
    motif_net_scores = {}
    for s, rec in probe_out:
        motif_target_scores[s] = rec.get("target", 0.0)
        motif_offtarget_scores[s] = rec.get("offtarget", 0.0)
        motif_net_scores[s] = rec.get("target", 0.0) - rec.get("offtarget", 0.0)

    # rank motifs by target channel; identify target vs off-target
    ranked_target = sorted(motif_target_scores.items(), key=lambda kv: kv[1], reverse=True)
    ranked_offtarget = sorted(motif_offtarget_scores.items(), key=lambda kv: -kv[1])
    # target motifs: those with high target score
    top_motifs = [s for s, v in ranked_target if v > 0.1][:4]
    if len(top_motifs) < 2:
        top_motifs = [s for s, _ in ranked_target[:4]]
    # off-target motifs: those with high offtarget score
    bottom_motifs = [s for s, v in ranked_offtarget if v > 0.05][:3]
    if len(bottom_motifs) < 1:
        bottom_motifs = [s for s, _ in ranked_offtarget[:3]]

    # build a candidate with top target motifs in optimal spacing
    best_seq = dna.random_seq(n, rng, gc=0.45)
    
    # Map probe sequences back to motif names
    probe_to_name = {}
    for name in motifs_sorted:
        m = ctx.motifs[name]
        base = dna.random_seq(n, rng, gc=0.45)
        probe_seq = dna.insert_motif(base, m["consensus"], n // 2)
        probe_to_name[probe_seq] = name
    
    # Select motif names for insertion, avoiding off-target motifs
    candidate_names = []
    for s in top_motifs:
        name = probe_to_name.get(s, None)
        if name and name not in bottom_motifs:
            candidate_names.append(name)
    
    # Insert candidate motifs with variable spacing to find optimal gaps
    spacing_values = [8, 10, 12, 14]
    best_combo = (candidate_names, spacing_values[1])
    best_combo_fit = -1.0
    
    for spacing in spacing_values:
        combo_seq = dna.random_seq(n, rng, gc=0.45)
        start = 30
        for i, name in enumerate(candidate_names):
            m = ctx.motifs[name]
            pos = start + i * spacing
            combo_seq = dna.insert_motif(combo_seq, m["consensus"], pos)
        combo_seq = dna.repair_gc(combo_seq, 0.45, rng, tolerance=0.03)
        combo_out = consider([combo_seq])
        if combo_out:
            combo_fit = combo_out[0][1].get("fitness", -1.0)
            if combo_fit > best_combo_fit:
                best_combo_fit = combo_fit
                best_combo = (candidate_names, spacing)
    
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