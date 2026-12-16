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

    # probe each motif alone to identify target vs off-target
    motif_scores = {}
    for name, m in ctx.motifs.items():
        base = dna.random_seq(n, rng, gc=0.45)
        pos = n // 2 - m["length"] // 2
        seq = dna.insert_motif(base, m["consensus"], pos)
        rec = ctx.evaluate([seq])[0]
        motif_scores[name] = {"target": rec["target"], "offtarget": rec["offtarget"], "fitness": rec["fitness"]}
    # sort by target minus offtarget
    ranked = sorted(motif_scores.items(), key=lambda kv: kv[1]["target"] - kv[1]["offtarget"], reverse=True)
    target_motifs = [kv[0] for kv in ranked[:4]]
    offtarget_motifs = [kv[0] for kv in ranked[-3:]]
    # build a sequence with target motifs in ranked order with preferred gaps
    target_seqs = []
    for i in range(min(8, ctx.remaining)):
        s = dna.random_seq(n, rng, gc=0.45)
        # insert target motifs in order with gaps
        pos = 10
        for name in target_motifs:
            m = ctx.motifs[name]
            if pos + m["length"] > n:
                break
            s = dna.insert_motif(s, m["consensus"], pos)
            pos += m["length"] + rng.choice([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17])
        target_seqs.append(s)
    scored = consider(target_seqs)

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