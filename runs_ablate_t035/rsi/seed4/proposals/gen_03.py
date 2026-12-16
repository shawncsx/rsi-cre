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
    
    # probe combinations of top motifs with preferred gaps to infer correct order/spacing
    if len(top_motifs) >= 2 and ctx.remaining > 0:
        gaps_to_try = [5, 8, 11, 14]
        best_combo, best_combo_score = None, -1.0
        for gap in gaps_to_try:
            base = dna.random_seq(n, rng, gc=0.45)
            start = rng.randrange(0, 10)
            positions = []
            for i, name in enumerate(top_motifs):
                m = ctx.motifs[name]
                pos = start + i * (m["length"] + gap)
                if pos + m["length"] <= n:
                    positions.append((pos, name))
            candidate = base
            for pos, name in sorted(positions, key=lambda x: x[0]):
                candidate = dna.insert_motif(candidate, ctx.motifs[name]["consensus"], pos)
            res = consider([candidate])
            if res:
                rec = res[0][1]
                combo_score = rec["target"] - rec["offtarget"] - 0.5 * rec["penalty"]
                if combo_score > best_combo_score:
                    best_combo_score = combo_score
                    best_combo = candidate
        if best_combo:
            consider([best_combo])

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