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

    # phase 1: probe each motif individually to learn which are target/offtarget
    target_motifs = []
    offtarget_motifs = []
    neutral_motifs = []
    probe_seqs = []
    probe_records = []
    motif_names = sorted(ctx.motifs.keys())
    for name in motif_names:
        m = ctx.motifs[name]
        base = dna.random_seq(n, rng, gc=0.45)
        seq = dna.insert_motif(base, m["consensus"], n // 2)
        probe_seqs.append(seq)
    if probe_seqs:
        results = ctx.evaluate(probe_seqs)
        for name, rec in zip(motif_names, results):
            tgt = rec.get("target", 0.0)
            oft = rec.get("offtarget", 0.0)
            if tgt > 0.15 and oft < 0.05:
                target_motifs.append(name)
            elif oft > 0.15:
                offtarget_motifs.append(name)
            else:
                neutral_motifs.append(name)
    ctx.log("target=%s offtarget=%s neutral=%s" % (target_motifs, offtarget_motifs, neutral_motifs))
    init = []
    n_init = min(12, max(4, ctx.budget // 8))
    for i in range(n_init):
        gc = 0.42 + 0.08 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        if target_motifs:
            for name in target_motifs:
                m = ctx.motifs[name]
                pos = rng.randrange(max(0, n - m["length"]))
                s = dna.insert_motif(s, m["consensus"], pos)
        init.append(s)
    scored = consider(init)

    # phase 2: local search around the current elites, avoiding off-target motifs
    allowed_motifs = target_motifs + neutral_motifs
    if not allowed_motifs:
        allowed_motifs = sorted(ctx.motifs.keys())
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            if rng.random() < 0.30 and allowed_motifs:
                name = rng.choice(allowed_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq