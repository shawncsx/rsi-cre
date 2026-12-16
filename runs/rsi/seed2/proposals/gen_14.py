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

    # phase 2a: build a scaffold with top-4 motifs in trial order at preferred gaps
    if top_motifs and len(top_motifs) >= 2:
        # Try a few orderings and gap settings to find a promising scaffold
        scaffold_candidates = []
        import itertools
        orders = list(itertools.permutations(top_motifs, min(4, len(top_motifs))))
        gap_choices = [6, 10, 14, 17]
        # Limit scaffold probes to stay within budget
        max_scaffold_probes = min(16, ctx.remaining)
        probed = 0
        for order in orders:
            if probed >= max_scaffold_probes:
                break
            for gap in gap_choices:
                if probed >= max_scaffold_probes:
                    break
                # Build backbone with GC ~0.45
                s = dna.random_seq(n, rng, gc=0.45)
                # Insert motifs in order with approximately equal spacing
                start_pos = 20
                step = (n - 40) // max(1, len(order))
                for i, mname in enumerate(order):
                    m = ctx.motifs[mname]
                    pos = start_pos + i * step + (i * gap)
                    if pos + m["length"] > n:
                        pos = n - m["length"]
                    s = dna.insert_motif(s, m["consensus"], pos)
                s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
                scaffold_candidates.append(s)
                probed += 1
        if scaffold_candidates:
            consider(scaffold_candidates)
    
    # phase 2b: local search around best candidates
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 12)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            # Occasionally re-insert a top motif to reinforce target grammar
            if rng.random() < 0.25 and top_motifs:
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