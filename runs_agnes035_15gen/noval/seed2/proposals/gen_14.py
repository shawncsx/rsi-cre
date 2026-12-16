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
            adjusted_fit = rec["fitness"] - (rec.get("offtarget", 0.0) * 0.5 + rec.get("penalty", 0.0) * 0.5)
            seen[s] = adjusted_fit
            if adjusted_fit > best_fit:
                best_fit, best_seq = adjusted_fit, s
        return [(s, rec) for s, rec in zip(fresh, out)]

    # phase 1: broad random sampling with varied GC and 0-2 random motifs
    init = []
    n_init = min(32, max(8, ctx.budget // 4))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        for _ in range(rng.randrange(0, 3)):
            name = rng.choice(sorted(ctx.motifs))
            m = ctx.motifs[name]
            pos = rng.randrange(0, n - m["length"])
            s = dna.insert_motif(s, m["consensus"], pos)
        init.append(s)
    scored = consider(init)

    # phase 2: probe single motifs, then pairwise to infer order and spacing
    motif_scores = {}
    for name, m in ctx.motifs.items():
        seq = dna.random_seq(n, rng, gc=0.45)
        pos = rng.randrange(0, n - m["length"])
        seq = dna.insert_motif(seq, m["consensus"], pos)
        res = ctx.evaluate([seq])[0]
        motif_scores[name] = res["fitness"] - res.get("offtarget", 0.0) - res.get("penalty", 0.0)
    top_motifs = sorted(motif_scores, key=lambda k: -motif_scores[k])[:3]
    
    # Probe pairwise order: test top2 motifs in both orders at a fixed gap
    learned_order = [top_motifs[0], top_motifs[1]]
    if len(top_motifs) >= 2 and ctx.remaining > 2:
        gap = 50
        seqs = []
        for order in [[top_motifs[0], top_motifs[1]], [top_motifs[1], top_motifs[0]]]:
            s = dna.random_seq(n, rng, gc=0.45)
            m0 = ctx.motifs[order[0]]
            m1 = ctx.motifs[order[1]]
            pos0 = rng.randrange(0, max(1, n - gap - m0["length"] - m1["length"]))
            s = dna.insert_motif(s, m0["consensus"], pos0)
            pos1 = pos0 + m0["length"] + gap
            pos1 = min(pos1, n - m1["length"])
            s = dna.insert_motif(s, m1["consensus"], pos1)
            seqs.append(s)
        results = ctx.evaluate(seqs)
        if results[0]["fitness"] - results[0].get("offtarget",0) > results[1]["fitness"] - results[1].get("offtarget",0):
            learned_order = [top_motifs[0], top_motifs[1]]
        else:
            learned_order = [top_motifs[1], top_motifs[0]]
    
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:4]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 8)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
            # Insert motifs in learned order with preferred spacing
            if len(learned_order) >= 2:
                m0 = ctx.motifs[learned_order[0]]
                m1 = ctx.motifs[learned_order[1]]
                base_pos = rng.randrange(0, max(1, n - 100))
                pos0 = min(base_pos, n - m0["length"])
                child = dna.insert_motif(child, m0["consensus"], pos0)
                gap = rng.randint(30, 70)
                pos1 = pos0 + m0["length"] + gap
                pos1 = min(pos1, n - m1["length"])
                child = dna.insert_motif(child, m1["consensus"], pos1)
            elif top_motifs:
                name = rng.choice(top_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.02)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq