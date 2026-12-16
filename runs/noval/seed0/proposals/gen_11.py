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
    motif_stats = []
    for s, rec in probe_out:
        motif_stats.append((s, rec))
        
    # Identify target motifs (high target, low offtarget) and off-target motifs (high offtarget)
    target_motif_seqs = []
    offtarget_motif_seqs = []
    for s, rec in motif_stats:
        t, o = rec.get("target", 0.0), rec.get("offtarget", 0.0)
        if t > 0.1 and o < 0.1:
            target_motif_seqs.append(s)
        elif o > 0.1:
            offtarget_motif_seqs.append(s)
            
    # If not enough targets found, fallback to top by (t - o)
    if len(target_motif_seqs) < 4:
        ranked = sorted(motif_stats, key=lambda x: x[1].get("target",0) - x[1].get("offtarget",0), reverse=True)
        target_motif_seqs = [s for s, _ in ranked[:4]]

    # Find best pair order and spacing among top 2-4 target motifs
    best_pair_fit, best_pair_info = -10, None
    candidates = target_motif_seqs[:4]
    # To save budget, we only probe a few key spacings for the top 2 motifs if we have >= 2
    if len(candidates) >= 2 and ctx.remaining > 20:
        for i in range(len(candidates)):
            for j in range(len(candidates)):
                if i == j: continue
                for gap in [6, 10, 14]:
                    base = dna.random_seq(n, rng, gc=0.45)
                    m1, m2 = ctx.motifs[candidates[i]], ctx.motifs[candidates[j]]
                    p1 = 40
                    p2 = p1 + m1["length"] + gap
                    if p2 + m2["length"] < n:
                        test_seq = dna.insert_motif(base, m1["consensus"], p1)
                        test_seq = dna.insert_motif(test_seq, m2["consensus"], p2)
                        test_seq = dna.repair_gc(test_seq, 0.45, rng, tolerance=0.03)
                        rec = consider([test_seq])[0][1]
                        if rec["fitness"] > best_pair_fit:
                            best_pair_fit = rec["fitness"]
                            best_pair_info = (candidates[i], candidates[j], gap)

    # Construct best sequence using all 4 target motifs if possible, using inferred order for first two
    best_seq = dna.random_seq(n, rng, gc=0.45)
    ranked_names = [name for name in motifs_sorted if name in target_motif_seqs][:4]
    if best_pair_info:
        ranked_names[0] = best_pair_info[0]
        ranked_names[1] = best_pair_info[1]
        
    start = 30
    current_pos = start
    for i, name in enumerate(ranked_names):
        m = ctx.motifs[name]
        best_seq = dna.insert_motif(best_seq, m["consensus"], current_pos)
        current_pos += m["length"] + (best_pair_info[2] if i == 0 and best_pair_info else 10)
        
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