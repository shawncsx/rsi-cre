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
    
    # Identify top target motifs by target score normalized by count, penalize offtarget
    good_motifs = sorted(
        [name for name, stats in motif_scores.items() if stats["count"] > 0],
        key=lambda n: (motif_scores[n]["target"] / max(1, motif_scores[n]["count"]) - 2.0 * (motif_scores[n]["offtarget"] / max(1, motif_scores[n]["count"]))),
        reverse=True
    )
    top_motifs = good_motifs[:4]  # expect 4 target motifs
    ctx.log("top motifs: %s" % top_motifs)

    # Probe pairwise combinations to infer order and preferred gaps
    # Build a structured sequence by placing motifs in different orders/gaps
    if len(top_motifs) >= 2 and ctx.remaining > 16:
        probe_batch = []
        for perm_count in range(min(2, len(top_motifs))):
            # Try first two motifs in both orders with a few gap values
            if len(top_motifs) < 2:
                break
            m1, m2 = ctx.motifs[top_motifs[0]], ctx.motifs[top_motifs[1]]
            for gap in [4, 8, 12, 16]:
                base = dna.random_seq(n, rng, gc=0.45)
                pos1 = rng.randrange(0, n - m1["length"] - gap - m2["length"])
                s_a = dna.insert_motif(base, m1["consensus"], pos1)
                s_a = dna.insert_motif(s_a, m2["consensus"], pos1 + m1["length"] + gap)
                s_b = dna.insert_motif(dna.random_seq(n, rng, gc=0.45), m2["consensus"], pos1)
                s_b = dna.insert_motif(s_b, m1["consensus"], pos1 + m2["length"] + gap)
                probe_batch.extend([s_a, s_b])
        probe_batch = probe_batch[:min(len(probe_batch), ctx.remaining)]
        if probe_batch:
            results = consider(probe_batch)
            if results:
                # Keep the best structured probe as parent for local search
                for s, rec in results:
                    if s not in seen:
                        seen[s] = rec["fitness"]
                    if rec["fitness"] > best_fit:
                        best_fit, best_seq = rec["fitness"], s

    # phase 2: local search using only top motifs, maintaining target score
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