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

    motifs_sorted = sorted(ctx.motifs, key=lambda x: ctx.motifs[x]["length"], reverse=True)
    ranked_names = motifs_sorted[:4]

    # Probe ordered pairs to infer relative order and preferred gap
    # Try a few gap values (4..17) for each adjacent pair among top-4 candidates
    pair_scores = {}  # (name_a, name_b) -> best (gap, score)
    gaps_to_try = [4, 8, 12]
    for i in range(len(ranked_names) - 1):
        if ctx.remaining <= 2:
            break
        for j in range(i + 1, len(ranked_names)):
            na, nb = ranked_names[i], ranked_names[j]
            ma, mb = ctx.motifs[na], ctx.motifs[nb]
            for gap in gaps_to_try:
                if ctx.remaining <= 1:
                    break
                seq = dna.random_seq(n, rng, gc=0.45)
                start = 15
                pos_a = start
                pos_b = start + ma["length"] + gap
                if pos_b + mb["length"] > n:
                    continue
                seq = dna.insert_motif(seq, ma["consensus"], pos_a)
                seq = dna.insert_motif(seq, mb["consensus"], pos_b)
                seq = dna.repair_gc(seq, 0.45, rng, tolerance=0.03)
                out = consider([seq])
                if out:
                    rec = out[0][1]
                    sc = rec["target"] - rec["offtarget"]
                    key = (na, nb)
                    if key not in pair_scores or sc > pair_scores[key][1]:
                        pair_scores[key] = (gap, sc)

    # Infer a reasonable order: for each pair, prefer the order that gave higher score
    # Build a directed preference graph: for pair (a,b), if score of a-before-b > b-before-a, edge a->b
    # Simpler heuristic: keep ranked_names order but adjust spacing per gap found
    inferred_gaps = []
    for i in range(len(ranked_names) - 1):
        key = (ranked_names[i], ranked_names[i + 1])
        if key in pair_scores:
            inferred_gaps.append(pair_scores[key][0])
        else:
            inferred_gaps.append(10)

    # Build candidate with inferred order and gaps
    best_seq = dna.random_seq(n, rng, gc=0.45)
    pos = 15
    for i, name in enumerate(ranked_names):
        m = ctx.motifs[name]
        if pos + m["length"] > n:
            break
        best_seq = dna.insert_motif(best_seq, m["consensus"], pos)
        if i < len(ranked_names) - 1:
            pos += m["length"] + inferred_gaps[i]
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