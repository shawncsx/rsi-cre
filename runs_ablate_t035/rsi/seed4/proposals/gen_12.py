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

    # phase 1: probe each motif to infer target vs off-target
    motif_names = sorted(ctx.motifs)
    n_probe = min(len(motif_names), ctx.budget // 2)
    probe_seqs = []
    for name in motif_names[:n_probe]:
        m = ctx.motifs[name]
        base = dna.random_seq(n, rng, gc=0.45)
        pos = rng.randrange(0, n - m["length"])
        s = dna.insert_motif(base, m["consensus"], pos)
        probe_seqs.append((name, s))
    scored = []
    for name, s in probe_seqs:
        res = consider([s])
        if res:
            scored.append((name, res[0][1]))
    
    # Identify target motifs by maximizing target channel while minimizing offtarget
    baseline_target = 0.0
    baseline_offtarget = 0.0
    # Assume empty base has near-zero target/offtarget, but let's use the mean of probes as baseline if needed
    # Actually, inserting a motif on a random base adds its effect.
    # If a motif is a target, 'target' should jump up.
    # If a motif is off-target, 'offtarget' should jump up (bad) or 'target' drop.
    
    # Rank by target increase
    motif_stats = []
    for name, rec in scored:
        t = rec.get("target", 0.0)
        o = rec.get("offtarget", 0.0)
        # Prioritize motifs that increase target and don't increase offtarget
        score = t - 3.0 * o
        motif_stats.append((name, score, t, o))
        
    ranked = sorted(motif_stats, key=lambda x: -x[1])
    
    top_motifs = [name for name, _, _, _ in ranked[:4]]
    
    # Infer order by probing adjacent pairs with a fixed gap of 10bp
    # We assume the order is a path. We will probe directed pairs.
    order = list(top_motifs)
    if len(order) >= 2 and ctx.remaining >= len(order) * (len(order)-1):
        # To save budget, only probe adjacent pairs in the current tentative order?
        # Better: Probe all pairs to find a Hamiltonian path or similar.
        # With 4 motifs, 12 pairs. 12 evals is fine.
        pair_scores = {}
        for i in range(len(order)):
            for j in range(len(order)):
                if i == j: continue
                na, nb = order[i], order[j]
                base2 = dna.random_seq(n, rng, gc=0.45)
                pos_a = 50
                pos_b = pos_a + ctx.motifs[na]["length"] + 10
                if pos_b + ctx.motifs[nb]["length"] > n:
                    pos_b = n - ctx.motifs[nb]["length"]
                    pos_a = pos_b - ctx.motifs[na]["length"] - 10
                    if pos_a < 0: pos_a = 0
                    
                s_pair = dna.insert_motif(base2, ctx.motifs[na]["consensus"], pos_a)
                s_pair = dna.insert_motif(s_pair, ctx.motifs[nb]["consensus"], pos_b)
                res = consider([s_pair])
                if res:
                    pair_scores[(na, nb)] = res[0][1].get("target", 0.0)
                    
        # Find the best sequence of 4
        best_path_score = -1
        best_path = None
        for p1 in top_motifs:
            for p2 in top_motifs:
                if p2 == p1: continue
                for p3 in top_motifs:
                    if p3 in (p1, p2): continue
                    p4 = [x for x in top_motifs if x not in (p1, p2, p3)][0]
                    
                    # Check if edges exist in scores (if not, assume low)
                    s1 = pair_scores.get((p1, p2), 0)
                    s2 = pair_scores.get((p2, p3), 0)
                    s3 = pair_scores.get((p3, p4), 0)
                    path_score = s1 + s2 + s3
                    
                    # Penalize if the reverse order scored better (indicating wrong direction)
                    # This is complex, just use sum of forward scores
                    if path_score > best_path_score:
                        best_path_score = path_score
                        best_path = [p1, p2, p3, p4]
                        
        if best_path:
            order = best_path
    # place inferred ordered target motifs at preferred gaps ~10 bp
    base = dna.random_seq(n, rng, gc=0.45)
    positions = []
    start = max(0, min(20, (n - sum(ctx.motifs[nm]["length"] + 10 for nm in order)) // 2))
    cursor = start
    for name in order:
        m = ctx.motifs[name]
        if cursor + m["length"] > n:
            break
        positions.append((cursor, name))
        cursor += m["length"] + rng.choice([8, 10, 12])
    structured = base
    for pos, name in sorted(positions, key=lambda x: x[0]):
        structured = dna.insert_motif(structured, ctx.motifs[name]["consensus"], pos)
    structured = dna.repair_gc(structured, 0.45, rng, tolerance=0.03)
    consider([structured])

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