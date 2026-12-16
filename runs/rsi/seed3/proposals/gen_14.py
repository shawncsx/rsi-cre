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

    # phase 1: probe each motif individually to infer target/offtarget channels
    motif_names = sorted(ctx.motifs.keys())
    target_motifs = []
    offtarget_motifs = []
    
    # Use ~128//12 ≈ 10 slots for probing if we probe all 12, or fewer if budget is tight
    # We will create one sequence per motif, inserting it in a neutral background
    probe_seqs = []
    probe_map = {}
    for name in motif_names:
        m = ctx.motifs[name]
        # Create a neutral background
        bg = dna.random_seq(n, rng, gc=0.45)
        # Insert the motif in the middle
        pos = (n - m["length"]) // 2
        seq = dna.insert_motif(bg, m["consensus"], pos)
        probe_seqs.append(seq)
        probe_map[seq] = name
        
    # Evaluate probes
    probe_results = []
    if ctx.remaining > 0:
        probe_results = consider(probe_seqs)
    
    # Rank motifs by target score while penalizing those with high offtarget
    motif_target_scores = {}
    motif_offtarget_scores = {}
    for s, rec in probe_results:
        name = probe_map.get(s)
        if name:
            target_score = rec.get("target", 0.0)
            offtarget_score = rec.get("offtarget", 0.0)
            motif_target_scores[name] = max(motif_target_scores.get(name, 0.0), target_score)
            motif_offtarget_scores[name] = max(motif_offtarget_scores.get(name, 0.0), offtarget_score)
    
    # Filter out motifs with significant offtarget signal
    safe_motifs = [m for m in motif_names if motif_offtarget_scores.get(m, 0.0) < 0.1]
    if not safe_motifs:
        safe_motifs = motif_names
    
    ranked_motifs = sorted(safe_motifs, key=lambda m: -motif_target_scores.get(m, 0.0))
    target_motifs = ranked_motifs[:4]
    offtarget_motifs = [m for m in motif_names if m not in target_motifs]

    # Probe ordered pairs of top candidate targets to infer order and gap
    top_candidates = sorted(target_motifs, key=lambda nm: -motif_target_scores.get(nm, 0.0))[:4]
    inferred_order = []
    if len(top_candidates) >= 2 and ctx.remaining > 0:
        pair_scores = {}
        budget_per_pair = max(1, ctx.remaining // (len(top_candidates) * len(top_candidates) * 3))
        evaluated_pairs = 0
        for a in top_candidates:
            for b in top_candidates:
                if a == b or evaluated_pairs >= budget_per_pair * len(top_candidates):
                    continue
                ma, mb = ctx.motifs[a], ctx.motifs[b]
                for gap in [4, 8, 12]:
                    if ctx.remaining <= 0:
                        break
                    pos_a = 50
                    pos_b = pos_a + ma["length"] + gap
                    if pos_b + mb["length"] > n:
                        continue
                    bg = dna.random_seq(n, rng, gc=0.45)
                    s = dna.insert_motif(bg, ma["consensus"], pos_a)
                    s = dna.insert_motif(s, mb["consensus"], pos_b)
                    if s not in seen:
                        res = consider([s])
                        evaluated_pairs += 1
                        if res:
                            r = res[0][1]
                            pair_score = r.get("target", 0.0) - 2.0 * r.get("offtarget", 0.0)
                            pair_scores.setdefault((a, b), 0.0)
                            pair_scores[(a, b)] += pair_score
        if pair_scores:
            ordered_pairs = sorted(pair_scores.items(), key=lambda x: -x[1])
            for (a, b), _ in ordered_pairs[:4]:
                if a not in inferred_order:
                    inferred_order.append(a)
                if b not in inferred_order:
                    inferred_order.append(b)
    if not inferred_order:
        inferred_order = top_candidates
    init = []
    n_init = min(16, max(8, ctx.budget // 6))
    ordered = inferred_order if inferred_order else target_motifs
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        if ordered:
            pos_cursor = 10
            for name in ordered:
                m = ctx.motifs[name]
                if pos_cursor + m["length"] >= n:
                    break
                pos = pos_cursor
                s = dna.insert_motif(s, m["consensus"], pos)
                pos_cursor = pos + m["length"] + rng.choice([4, 6, 8, 10, 12, 14, 16])
        init.append(s)
    if ctx.remaining > 0:
        consider(init)

    # phase 2: local search around the current elites
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 8)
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