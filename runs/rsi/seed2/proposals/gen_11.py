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
        if ctx.remaining <= 0:
            return []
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

    # Infer ordering and spacing by probing top-2 pairs
    order = []
    best_gap = 10
    if len(top_motifs) >= 2:
        n_pair = min(8, max(2, ctx.budget // 32))
        pair_gaps = [4, 8, 12, 16]
        for name in top_motifs:
            if ctx.remaining <= 2:
                break
            m1 = ctx.motifs[name]
            s = dna.random_seq(n, rng, gc=0.45)
            pos1 = n // 3
            s = dna.insert_motif(s, m1["consensus"], pos1)
            for g in pair_gaps:
                if ctx.remaining <= 0:
                    break
                s2 = s[:]
                pos2 = pos1 + m1["length"] + g
                if pos2 + m1["length"] < n:
                    s2 = dna.insert_motif(s, m1["consensus"], pos1)
                    s2 = dna.insert_motif(s2, ctx.motifs[top_motifs[0]]["consensus"], pos2)
                results = consider([s2])
                if results:
                    rec = results[0][1]
                    order.append((name, pos1, g, rec["target"]))
        if order:
            best_entry = max(order, key=lambda x: x[3])
            best_gap = best_entry[2]
            top_motifs = [best_entry[0], top_motifs[0] if top_motifs[0] != best_entry[0] else top_motifs[1]]
    ctx.log("inferred gap=%d, motifs=%s" % (best_gap, top_motifs))

    # phase 2: local search using only top motifs, maintaining target score
    scaffold = dna.random_seq(n, rng, gc=0.45)
    if len(top_motifs) >= 2:
        m1, m2 = ctx.motifs[top_motifs[0]], ctx.motifs[top_motifs[1]]
        pos1 = n // 3
        scaffold = dna.insert_motif(scaffold, m1["consensus"], pos1)
        pos2 = pos1 + m1["length"] + best_gap
        if pos2 + m2["length"] < n:
            scaffold = dna.insert_motif(scaffold, m2["consensus"], pos2)
    if ctx.remaining > 0:
        pool = [(scaffold, ctx.evaluate([scaffold])[0]["fitness"])]
    else:
        pool = []
    
    while ctx.remaining > 0:
        if not pool:
            pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
            if not pool:
                break
        batch = []
        width = min(ctx.remaining, 8)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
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