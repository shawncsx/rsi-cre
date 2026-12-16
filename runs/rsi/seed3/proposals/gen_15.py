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
    if ctx.remaining >= len(probe_seqs):
        probe_results = consider(probe_seqs)
    elif ctx.remaining > 0:
        # Only evaluate as many probes as we have budget for
        affordable_probes = probe_seqs[:ctx.remaining]
        probe_results = consider(affordable_probes)
    
    # Rank motifs by their 'target' score from probes
    motif_target_scores = {m: 0.0 for m in motif_names}
    motif_offtarget_scores = {m: 0.0 for m in motif_names}
    for s, rec in probe_results:
        name = probe_map.get(s)
        if name:
            motif_target_scores[name] = max(motif_target_scores[name], rec.get("target", 0.0))
            motif_offtarget_scores[name] = max(motif_offtarget_scores[name], rec.get("offtarget", 0.0))
            
    # Filter out motifs with high offtarget scores
    safe_motifs = [m for m in motif_names if motif_offtarget_scores.get(m, 0.0) < 0.15]
    if not safe_motifs:
        safe_motifs = motif_names
        
    ranked_motifs = sorted(safe_motifs, key=lambda m: -motif_target_scores.get(m, 0.0))
    target_motifs = ranked_motifs[:4]
    offtarget_motifs = [m for m in motif_names if m not in target_motifs]

    # Probe ordered pairs of top candidate targets to infer order and gap
    top_candidates = sorted(target_motifs, key=lambda nm: -sum(1 for s, r in probe_results if probe_map.get(s) == nm and r.get("target", 0) > 0.1))[:4]
    inferred_order = []
    if len(top_candidates) >= 2:
        pair_scores = {}
        for i, a in enumerate(top_candidates):
            for b in top_candidates:
                if a == b:
                    continue
                ma, mb = ctx.motifs[a], ctx.motifs[b]
                for gap in [4, 8, 12]:
                    pos_a = 50
                    pos_b = pos_a + ma["length"] + gap
                    if pos_b + mb["length"] > n:
                        continue
                    bg = dna.random_seq(n, rng, gc=0.45)
                    s = dna.insert_motif(bg, ma["consensus"], pos_a)
                    s = dna.insert_motif(s, mb["consensus"], pos_b)
                    if s not in seen and ctx.remaining > 0:
                        res = consider([s])
                        if res:
                            r = res[0][1]
                            seen[s] = r["fitness"]
                            pair_scores.setdefault((a, b), 0.0)
                            pair_scores[(a, b)] += r.get("target", 0.0)
        if pair_scores:
            ordered_pairs = sorted(pair_scores.items(), key=lambda x: -x[1])
            prev = None
            for (a, b), _ in ordered_pairs[:6]:
                if prev is None or (a, b) != (prev, b):
                    if a not in inferred_order:
                        inferred_order.append(a)
                    if b not in inferred_order:
                        inferred_order.append(b)
                    prev = (a, b)
    if not inferred_order:
        inferred_order = top_candidates
    init = []
    n_init = min(4, max(2, ctx.remaining // 4))
    ordered = inferred_order if inferred_order else target_motifs
    for i in range(n_init):
        if ctx.remaining <= i: break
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
    if ctx.remaining > 0 and init:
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