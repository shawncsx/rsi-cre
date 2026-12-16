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
        for s in fresh:
            if s in out:
                rec = out[s]
            else:
                continue
            seen[s] = rec["fitness"]
            if rec["fitness"] > best_fit:
                best_fit, best_seq = rec["fitness"], s
        return [(s, out[s]) for s in fresh]

    # Phase 1: probe each motif individually to classify as target or off-target
    motif_stats = {name: {"target": 0.0, "offtarget": 0.0, "count": 0} for name in ctx.motifs}
    probe_seqs = []
    for name, m in ctx.motifs.items():
        base = dna.random_seq(n, rng, gc=0.45)
        pos = rng.randrange(0, n - m["length"])
        s = dna.insert_motif(base, m["consensus"], pos)
        probe_seqs.append((s, name))
    
    # Evaluate all probes
    probe_results = consider([s for s, _ in probe_seqs])
    probe_dict = {s: rec for s, rec in probe_results}
    for s, name in probe_seqs:
        if s in probe_dict:
            rec = probe_dict[s]
            motif_stats[name]["target"] += rec["target"]
            motif_stats[name]["offtarget"] += rec["offtarget"]
            motif_stats[name]["count"] += 1
    
    # Rank motifs by target affinity minus off-target penalty
    ranked_motifs = sorted(ctx.motifs.keys(), key=lambda name: motif_stats[name]["target"] - 2*motif_stats[name]["offtarget"], reverse=True)
    target_motifs = ranked_motifs[:6]
    off_target_motifs = ranked_motifs[-3:]
    
    ctx.log("Motif ranking: " + ", ".join([f"{m}:{motif_stats[m]['target']:.2f}t/{motif_stats[m]['offtarget']:.2f}o" for m in ranked_motifs]))
    
    # Phase 2: Greedy construction with target motifs, avoiding off-targets
    # Infer order by trying pairs/triples
    best_combo, best_combo_fit = "", -1.0
    n_target = min(4, len(target_motifs))
    
    # Try combinations of top 4 target motifs in different orders
    import itertools
    top_targets = target_motifs[:4]
    for perm in itertools.permutations(top_targets[:3]):
        if ctx.remaining < 2:
            break
        # Build sequence with these motifs at preferred gaps
        s = dna.random_seq(n, rng, gc=0.45)
        positions = []
        current_pos = 20
        for motif_name in perm:
            m = ctx.motifs[motif_name]
            gap = rng.choice([5, 8, 12, 15])
            pos = min(current_pos + gap, n - m["length"] - 1)
            s = dna.insert_motif(s, m["consensus"], pos)
            positions.append(pos + m["length"])
            current_pos = pos + m["length"]
        
        recs = consider([s])
        if recs:
            # consider returns list of (seq, rec_dict) tuples
            rec = recs[0][1]
            if rec["fitness"] > best_combo_fit:
                best_combo_fit = rec["fitness"]
                best_combo = s
    
    # Phase 3: Local search around best combo
    if best_combo:
        current_best = best_combo
    else:
        current_best = max(seen, key=seen.get)
    
    while ctx.remaining > 0:
        width = min(ctx.remaining, 8)
        batch = []
        for _ in range(width):
            child = dna.mutate(current_best, rng, n_subs=rng.choice([1, 2]))
            # Sometimes try adding a target motif
            if rng.random() < 0.3 and target_motifs:
                name = rng.choice(target_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        
        recs = consider(batch)
        if not recs:
            break
        # Update current_best if found better
        for s, rec in recs:
            if rec["fitness"] > best_fit:
                best_fit = rec["fitness"]
                best_seq = s
                current_best = s

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq