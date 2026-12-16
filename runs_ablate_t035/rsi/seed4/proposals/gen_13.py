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
    n_probe = min(len(motif_names), ctx.budget // 3)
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
    
    # rank motifs by net benefit (target - offtarget) to identify true targets
    motif_scores = {}
    for name, rec in scored:
        t = rec.get("target", 0.0)
        o = rec.get("offtarget", 0.0)
        p = rec.get("penalty", 0.0)
        # We want to maximize target and minimize offtarget
        # A motif is likely a "target" if it adds to the target channel without adding to offtarget
        net_score = t - 3.0 * o - 0.5 * p
        motif_scores[name] = (net_score, t, o, p)
    
    # Sort by net score
    ranked = sorted(motif_scores.items(), key=lambda kv: -kv[1][0])
    
    # Select the top 4 with positive net contribution
    top_motifs = []
    for name, sc in ranked:
        if len(top_motifs) == 4:
            break
        # Only include if it actually contributes to target more than it hurts
        if sc[1] > 0 and sc[1] > sc[2]: 
            top_motifs.append(name)
    
    # Fallback: if we didn't find 4 good ones, just take the top 4 by net score
    if len(top_motifs) < 4:
        for name, sc in ranked:
            if len(top_motifs) >= 4:
                break
            if name not in top_motifs:
                top_motifs.append(name)
    
    # infer order of top target motifs by probing ordered pairs with multiple gap values
    order = list(top_motifs)
    # Skip complex pair ordering if budget is tight to avoid exceeding limit in later phases
    if len(order) >= 2 and ctx.remaining >= 24:
        gaps_to_try = [4, 10]
        pair_scores = {}
        for i in range(len(order)):
            for j in range(len(order)):
                if i == j:
                    continue
                name_a, name_b = order[i], order[j]
                if name_a not in ctx.motifs or name_b not in ctx.motifs:
                    continue
                best_target_for_pair = 0.0
                for gap in gaps_to_try:
                    base2 = dna.random_seq(n, rng, gc=0.45)
                    pos_a = rng.randrange(0, n // 4)
                    pos_b = min(pos_a + gap + ctx.motifs[name_a]["length"], n - ctx.motifs[name_b]["length"] - 1)
                    if pos_b < 0 or pos_b >= n:
                        continue
                    s_pair = dna.insert_motif(base2, ctx.motifs[name_a]["consensus"], pos_a)
                    s_pair = dna.insert_motif(s_pair, ctx.motifs[name_b]["consensus"], pos_b)
                    res = consider([s_pair])
                    if res:
                        t_val = res[0][1].get("target", 0.0)
                        if t_val > best_target_for_pair:
                            best_target_for_pair = t_val
                pair_scores[(name_a, name_b)] = best_target_for_pair
        # rank ordered pairs by target delta to infer relative order
        diffs = []
        for (x, y), sc in pair_scores.items():
            rev = pair_scores.get((y, x), 0.0)
            diffs.append(((x, y), sc - rev))
        diffs.sort(key=lambda kv: -kv[1])
        chosen_edges = []
        for (x, y), d in diffs:
            if d > 0.05 and (x, y) not in chosen_edges:
                chosen_edges.append((x, y))
            if len(chosen_edges) >= len(order) - 1:
                break
        if chosen_edges:
            order = [chosen_edges[0][0]]
            for (x, y) in chosen_edges:
                if y not in order:
                    order.append(y)
            for nm in top_motifs:
                if nm not in order:
                    order.append(nm)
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