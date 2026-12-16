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
    
    # Identify top target motifs using target and offtarget channels
    candidate_motifs = []
    for name, stats in motif_scores.items():
        if stats["count"] > 0:
            t_score = stats["target"] / stats["count"]
            o_score = stats["offtarget"] / stats["count"]
            if t_score > 0.05 and o_score < 0.05:
                candidate_motifs.append((name, t_score - 2.0 * o_score))
    candidate_motifs.sort(key=lambda x: -x[1])
    top_motifs = [name for name, _ in candidate_motifs[:4]]
    ctx.log("top motifs: %s" % top_motifs)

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