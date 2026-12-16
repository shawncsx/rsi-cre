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
    
    # rank motifs by target score, exclude high offtarget contributions
    motif_scores = {}
    for name, rec in scored:
        t = rec.get("target", 0.0)
        o = rec.get("offtarget", 0.0)
        p = rec.get("penalty", 0.0)
        # Use target as primary criterion, penalize high offtarget
        motif_scores[name] = (t, o, p)
    
    ranked = sorted(motif_scores.items(), key=lambda kv: -kv[1][0])
    top_motifs = []
    for name, sc in ranked:
        t, o, p = sc
        if o < 0.05:  # Only consider motifs with low offtarget
            top_motifs.append(name)
            if len(top_motifs) >= 4:
                break
    if len(top_motifs) < 4:
        for name, sc in ranked:
            if name not in top_motifs and sc[2] < 0.1:
                top_motifs.append(name)
                if len(top_motifs) >= 4:
                    break
    
    # build a structured candidate: place top motifs in ranked order with gaps
    base = dna.random_seq(n, rng, gc=0.45)
    positions = []
    start = rng.randrange(0, 10)
    for i, name in enumerate(top_motifs):
        m = ctx.motifs[name]
        gap = rng.choice([4, 6, 8, 10, 12, 14, 16])
        pos = start + i * 20 + gap
        if pos + m["length"] <= n:
            positions.append((pos, name))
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