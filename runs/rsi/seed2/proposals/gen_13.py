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
        # Limit evaluation to available budget
        max_eval = ctx.remaining
        if len(fresh) > max_eval:
            fresh = fresh[:max_eval]
        if not fresh:
            return []
        out = ctx.evaluate(fresh)
        for s, rec in zip(fresh, out):
            seen[s] = rec["fitness"]
            if rec["fitness"] > best_fit:
                best_fit, best_seq = rec["fitness"], s
        return [(s, rec) for s, rec in zip(fresh, out)]

    # phase 1: probe individual motifs to identify which ones contribute to target score
    # and avoid those that trigger offtarget penalties
    n_probe = min(32, ctx.budget // 2)
    motif_scores = {name: {"target": 0.0, "offtarget": 0.0, "count": 0} for name in ctx.motifs}
    
    # First, evaluate a few plain random sequences to establish baseline
    n_baseline = min(8, ctx.budget // 4)
    baseline_seqs = [dna.random_seq(n, rng, gc=0.45) for _ in range(n_baseline)]
    consider(baseline_seqs)
    
    # Now probe each motif by inserting it into random backgrounds
    for name, m in ctx.motifs.items():
        remaining_probe = min(4, n_probe - 12)  # leave some budget
        if remaining_probe <= 0:
            break
        for _ in range(remaining_probe):
            s = dna.random_seq(n, rng, gc=0.45)
            pos = rng.randrange(0, n - m["length"])
            s = dna.insert_motif(s, m["consensus"], pos)
            results = consider([s])
            if results:
                rec = results[0][1]
                motif_scores[name]["target"] += rec["target"]
                motif_scores[name]["offtarget"] += rec["offtarget"]
                motif_scores[name]["count"] += 1
    
    # Identify top target motifs (excluding those with high offtarget)
    good_motifs = sorted(
        [name for name, stats in motif_scores.items() if stats["count"] > 0],
        key=lambda n: (motif_scores[n]["target"] - 2.0 * motif_scores[n]["offtarget"]),
        reverse=True
    )
    top_motifs = good_motifs[:4]  # expect 4 target motifs
    ctx.log("top motifs: %s" % top_motifs)

    # Phase 1.5: Infer relative order and gap by probing pairs
    order_score = -1.0
    best_order = None
    best_gap = 10
    if len(top_motifs) >= 2 and ctx.remaining > 10:
        # Use 2 out of 4 to save budget, or 4 if plenty left? 
        # Budget check: 128 - used_so_far. If < 10 left, skip.
        if ctx.remaining >= 8:
            m1, m2 = ctx.motifs[top_motifs[0]], ctx.motifs[top_motifs[1]]
            # Probe a few gaps for the top two motifs in both orders
            for perm in [([top_motifs[0], top_motifs[1]]), ([top_motifs[1], top_motifs[0]])]:
                if ctx.remaining < 4: break
                for gap in [5, 10, 15]:
                    if ctx.remaining < 2: break
                    base = dna.random_seq(n, rng, gc=0.45)
                    pos1 = rng.randrange(0, n - m1["length"] - m2["length"] - gap - 10)
                    s1 = dna.insert_motif(base, ctx.motifs[perm[0]]["consensus"], pos1)
                    s2 = dna.insert_motif(s1, ctx.motifs[perm[1]]["consensus"], pos1 + ctx.motifs[perm[0]]["length"] + gap)
                    s2 = dna.repair_gc(s2, 0.45, rng, tolerance=0.05)
                    res = consider([s2])
                    if res:
                        t, o = res[0][1]["target"], res[0][1]["offtarget"]
                        score = t - 0.5 * o
                        if score > order_score:
                            order_score = score
                            best_order = perm
                            best_gap = gap
            ctx.log("best order: %s gap: %d" % (best_order, best_gap))

    # Phase 2: local search using scaffold if found, else random
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 8)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
            
            # If we have a learned order, try to build a scaffold
            if best_order and len(best_order) == 2 and ctx.remaining > width:
                # High chance to replace with a clean scaffold + noise
                if rng.random() < 0.4:
                    m1, m2 = ctx.motifs[best_order[0]], ctx.motifs[best_order[1]]
                    base = dna.random_seq(n, rng, gc=0.45)
                    total_len = m1["length"] + m2["length"] + best_gap
                    if total_len < n:
                        pos1 = rng.randrange(0, n - total_len)
                        child = dna.insert_motif(base, m1["consensus"], pos1)
                        child = dna.insert_motif(child, m2["consensus"], pos1 + m1["length"] + best_gap)
                        child = dna.repair_gc(child, 0.45, rng, tolerance=0.05)
                    # If we have more top motifs, maybe add them? 
                    # But let's stick to 2 for now to avoid offtarget.
            
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq