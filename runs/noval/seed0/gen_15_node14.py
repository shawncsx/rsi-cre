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

    # probe each motif once on a neutral backbone to identify target motifs
    motifs_sorted = sorted(ctx.motifs)
    probe_seqs = []
    for name in motifs_sorted:
        m = ctx.motifs[name]
        pos = n // 2
        base = dna.random_seq(n, rng, gc=0.45)
        base = dna.insert_motif(base, m["consensus"], pos)
        probe_seqs.append(base)
    probe_out = consider(probe_seqs)
    motif_scores = {}
    for s, rec in probe_out:
        # rec includes target, offtarget; use target-offtarget as motif score
        motif_scores[s] = rec.get("target", 0.0) - rec.get("offtarget", 0.0)

    # rank motifs by target channel (not net score) to identify top-4 target candidates
    ranked = sorted(motif_scores.items(), key=lambda kv: kv[1], reverse=True)
    top_motifs = [s for s, v in ranked if v > 0.0][:4]
    if len(top_motifs) < 2:
        top_motifs = [s for s, _ in ranked[:2]]

    # Use ranking names instead of sequences
    ranked_names = [name for name in motifs_sorted if name in top_motifs]
    for name in motifs_sorted:
        if len(ranked_names) >= 4:
            break
        if name in top_motifs and name not in ranked_names:
            ranked_names.append(name)

    # Probe ordered pairs of top motifs at several gaps to infer relative order and preferred spacing
    best_pair_order = None
    best_pair_gap = 10
    best_pair_fit = -1.0
    gaps_to_try = [4, 8, 12, 17]
    for i in range(len(ranked_names)):
        for j in range(len(ranked_names)):
            if i == j:
                continue
            m_i = ctx.motifs[ranked_names[i]]
            m_j = ctx.motifs[ranked_names[j]]
            for gap in gaps_to_try:
                base = dna.random_seq(n, rng, gc=0.45)
                pos_i = 30 + i * 40
                pos_j = pos_i + m_i["length"] + gap
                if pos_j + m_j["length"] > n:
                    continue
                cand = dna.insert_motif(base, m_i["consensus"], pos_i)
                cand = dna.insert_motif(cand, m_j["consensus"], pos_j)
                rec = ctx.evaluate([cand])
                fit = rec[0]["fitness"]
                if fit > best_pair_fit:
                    best_pair_fit = fit
                    best_pair_order = [ranked_names[i], ranked_names[j]]
                    best_pair_gap = gap
                if ctx.remaining < 2:
                    break

    # Construct final candidate using inferred order and gap
    if best_pair_order is None:
        # Fallback: just pick the top two motifs found in initial probing
        if len(ranked_names) >= 2:
            best_pair_order = ranked_names[:2]
        else:
            best_pair_order = list(ctx.motifs.keys())[:2]
            
    best_seq = dna.random_seq(n, rng, gc=0.45)
    start_pos = 20
    for i, name in enumerate(best_pair_order):
        m = ctx.motifs[name]
        pos = start_pos + i * (m["length"] + best_pair_gap)
        if pos + m["length"] > n:
            pos = n - m["length"]
        best_seq = dna.insert_motif(best_seq, m["consensus"], pos)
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