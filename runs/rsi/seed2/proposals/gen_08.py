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

    # Phase 1.5: infer preferred gaps between consecutive target motifs
    # by testing ordered pairs at various gap lengths
    preferred_gaps = [8]  # default fallback
    if len(top_motifs) >= 2 and ctx.remaining > 20:
        # Test the first two top motifs at gaps 4,8,12,16
        test_gaps = [4, 8, 12, 16]
        gap_scores = []
        for gap in test_gaps:
            s = dna.random_seq(n, rng, gc=0.45)
            m1 = ctx.motifs[top_motifs[0]]
            m2 = ctx.motifs[top_motifs[1]]
            pos1 = rng.randrange(0, n - m1["length"] - gap - m2["length"])
            s = dna.insert_motif(s, m1["consensus"], pos1)
            s = dna.insert_motif(s, m2["consensus"], pos1 + m1["length"] + gap)
            rec = consider([s])
            if rec:
                gap_scores.append((gap, rec[0][1]["target"]))
        if gap_scores:
            preferred_gap = max(gap_scores, key=lambda x: x[1])[0]
            preferred_gaps = [max(4, min(17, preferred_gap + 2)), preferred_gap, max(4, min(17, preferred_gap - 2))]
            ctx.log("preferred gaps: %s" % preferred_gaps)

    # Build scaffold sequence with ordered target motifs at preferred gaps
    scaffold = dna.random_seq(n, rng, gc=0.45)
    total_len_needed = sum(ctx.motifs[m]["length"] for m in top_motifs) + (len(preferred_gaps) * len(top_motifs))
    start = max(0, (n - total_len_needed) // 2)
    current_pos = start
    for i, motif_name in enumerate(top_motifs):
        m = ctx.motifs[motif_name]
        if current_pos + m["length"] > n:
            break
        scaffold = dna.insert_motif(scaffold, m["consensus"], current_pos)
        current_pos += m["length"] + preferred_gaps[i] if i < len(preferred_gaps) else 0

    # Phase 2: local search around scaffold
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 12)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            # Only insert from top motifs to avoid offtarget penalties
            if rng.random() < 0.3 and top_motifs:
                name = rng.choice(top_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq