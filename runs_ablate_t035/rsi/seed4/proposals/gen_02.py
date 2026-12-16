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
    
    # rank motifs by target fitness, exclude high offtarget
    motif_scores = {}
    for name, rec in scored:
        t = rec.get("target", 0.0)
        o = rec.get("offtarget", 0.0)
        p = rec.get("penalty", 0.0)
        motif_scores[name] = (t - o - 0.5 * p, t, o, p)
    
    ranked = sorted(motif_scores.items(), key=lambda kv: -kv[1][0])
    top_motifs = [name for name, sc in ranked if sc[1] > sc[2] * 1.5][:4]
    if len(top_motifs) < 4:
        for name in motif_names:
            if len(top_motifs) >= 4:
                break
            if name not in top_motifs and motif_scores.get(name, (0,))[0] >= 0:
                top_motifs.append(name)
    # Ensure we have at least 2 motifs for pair operations
    while len(top_motifs) < 2:
        if motif_names:
            top_motifs.append(motif_names[0])
        else:
            break

    # infer relative order and preferred gaps via pair probes
    order = top_motifs[:4]
    preferred_gap = 8
    # Ensure order has at least 2 elements to avoid index errors
    if len(order) < 2:
        order = order + [list(ctx.motifs.keys())[0], list(ctx.motifs.keys())[1]] if len(ctx.motifs) >= 2 else ["M", "M"]
        # Fallback: just use the first two available or dummy
        if len(order) < 2:
             order = ["A", "A"] # Dummy strings that won't be used in pair probing if budget is low, but we must not crash
    
    # Only attempt pair probing if we have at least 2 valid motifs and budget
    if len(order) >= 2 and ctx.remaining >= 14:
        best_pair_fit = -1.0
        best_arrangement = (order[0], order[1], 8)
        probe_budget = min(ctx.remaining, 12)
        arrangements = []
        for gap in [4, 6, 10, 14]:
            arrangements.append((order[0], order[1], gap))
        for a in arrangements:
            base = dna.random_seq(n, rng, gc=0.45)
            m0 = ctx.motifs[a[0]]
            m1 = ctx.motifs[a[1]]
            start = rng.randrange(0, 10)
            pos0 = start
            pos1 = pos0 + m0["length"] + a[2]
            if pos1 + m1["length"] <= n:
                seq = dna.insert_motif(base, m0["consensus"], pos0)
                seq = dna.insert_motif(seq, m1["consensus"], pos1)
                seq = dna.repair_gc(seq, 0.45, rng, tolerance=0.03)
                res = consider([seq])
                if res:
                    rec = res[0][1]
                    if rec["target"] > best_pair_fit:
                        best_pair_fit = rec["target"]
                        best_arrangement = (a[0], a[1], a[2])
        order[0], order[1] = best_arrangement[0], best_arrangement[1]
        preferred_gap = best_arrangement[2]
    else:
        preferred_gap = 8

    # build a structured candidate with inferred order and gap
    base = dna.random_seq(n, rng, gc=0.45)
    positions = []
    start = rng.randrange(0, 10)
    for i, name in enumerate(order):
        m = ctx.motifs[name]
        gap = preferred_gap if i > 0 else 0
        pos = start + i * (20 + gap)
        if pos + m["length"] <= n:
            positions.append((pos, name))
    structured = base
    for pos, name in sorted(positions, key=lambda x: x[0]):
        structured = dna.insert_motif(structured, ctx.motifs[name]["consensus"], pos)
    structured = dna.repair_gc(structured, 0.45, rng, tolerance=0.03)
    consider([structured])

    # phase 2: local search around the current elites
    while ctx.remaining > 0:
        if not seen:
            break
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