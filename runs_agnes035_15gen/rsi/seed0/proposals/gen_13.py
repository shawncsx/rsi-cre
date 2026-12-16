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

    # phase 1: probe each motif individually on a fixed neutral baseline to
    # discover which motifs the assay rewards and which are off-target
    baseline = dna.repair_gc(dna.random_seq(n, rng, gc=0.45), 0.45, rng, tolerance=0.03)
    probe_seqs = [baseline]
    probe_records = consider(probe_seqs)
    base_fit = probe_records[0][1]["fitness"] if probe_records else -1.0

    motif_signals = {}
    for mname in sorted(ctx.motifs):
        m = ctx.motifs[mname]
        cand = dna.insert_motif(baseline, m["consensus"], n // 2)
        cand = dna.repair_gc(cand, 0.45, rng, tolerance=0.03)
        recs = consider([cand])
        if recs:
            fit = recs[0][1]["fitness"]
            motif_signals[mname] = fit - base_fit

    # keep only motifs with positive signal for the local search
    good_motifs = [m for m in sorted(motif_signals) if motif_signals[m] > 0.005]
    if not good_motifs:
        good_motifs = list(sorted(ctx.motifs))[:4]

    # phase 2: seed with combinations of the best positive-signal motifs
    init = []
    n_init = min(24, max(8, ctx.budget // 8))
    for i in range(n_init):
        s = dna.random_seq(n, rng, gc=0.45)
        s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
        n_ins = min(len(good_motifs), rng.randrange(1, len(good_motifs) + 1))
        chosen = rng.sample(good_motifs, n_ins)
        rng.shuffle(chosen)
        for k, mname in enumerate(chosen):
            mm = ctx.motifs[mname]
            pos = int(n * (k + 1) / (n_ins + 1))
            pos = max(0, min(pos, n - mm["length"]))
            s = dna.insert_motif(s, mm["consensus"], pos)
        s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
        init.append(s)
    scored = consider(init)

    # phase 3: local search around the current elites using only positive-signal motifs
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
            if rng.random() < 0.4:
                n_ins = min(len(good_motifs), rng.randrange(1, min(len(good_motifs), 3) + 1))
                chosen = rng.sample(good_motifs, n_ins)
                rng.shuffle(chosen)
                for mname in chosen:
                    mm = ctx.motifs[mname]
                    pos = rng.randrange(0, max(1, n - mm["length"]))
                    child = dna.insert_motif(child, mm["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq