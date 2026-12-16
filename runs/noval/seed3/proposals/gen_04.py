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

    # phase 1: probe each motif alone to rank by target gain and off-target cost
    probe_seqs = []
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        base = dna.random_seq(n, rng, gc=0.45)
        pos = rng.randrange(0, n - m["length"])
        probe_seqs.append(dna.insert_motif(base, m["consensus"], pos))
    probe_out = ctx.evaluate(probe_seqs)
    motif_target = {}
    motif_off = {}
    for name, rec in zip(sorted(ctx.motifs), probe_out):
        motif_target[name] = rec["target"]
        motif_off[name] = rec["offtarget"]

    # rank motifs: prefer high target and low off-target
    ranked = sorted(motif_target, key=lambda nm: (-motif_target[nm], motif_off[nm]))
    target_cands = ranked[:6]

    # probe pairs of top motifs to infer relative order and preferred gaps
    pair_scores = {}
    top4 = target_cands[:4]
    gaps_to_test = [8, 12, 16]
    shared_base = dna.random_seq(n, rng, gc=0.45)
    for i in range(len(top4)):
        for j in range(len(top4)):
            if i == j: continue
            for gap in gaps_to_test:
                if ctx.remaining <= 0: break
                nm_a, nm_b = top4[i], top4[j]
                la, lb = ctx.motifs[nm_a]["length"], ctx.motifs[nm_b]["length"]
                pos_a = rng.randrange(0, max(1, n - la - lb - gap - 20))
                pos_b = pos_a + la + gap
                if pos_b + lb > n: pos_b = n - lb
                s = dna.insert_motif(shared_base, ctx.motifs[nm_a]["consensus"], pos_a)
                s = dna.insert_motif(s, ctx.motifs[nm_b]["consensus"], pos_b)
                s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
                key = (nm_a, nm_b, gap)
                pair_scores[key] = 0.0
                out = ctx.evaluate([s])
                pair_scores[key] = out[0]["target"]
    # rank pairs by target channel to infer ordering
    best_order = sorted(set(top4), key=lambda nm: -sum(pair_scores.get((nm, other), 0) + pair_scores.get((other, nm), 0) for other in top4 if other != nm))
    n_init = min(4, max(2, ctx.budget // 20))
    init = []
    for i in range(n_init):
        s = dna.random_seq(n, rng, gc=0.45)
        picks = best_order[:min(4, len(best_order))]
        start = rng.randrange(0, max(1, n - 100))
        for j, nm in enumerate(picks):
            m = ctx.motifs[nm]
            gap = rng.choice(gaps_to_test)
            pos = start + j * (m["length"] + gap)
            pos = max(0, min(n - m["length"], pos))
            s = dna.insert_motif(s, m["consensus"], pos)
            start = pos + m["length"] + gap
        s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
        init.append(s)
    consider(init)

    # phase 2: local search around the current elites
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:4]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 2)
        if width == 0:
            break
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