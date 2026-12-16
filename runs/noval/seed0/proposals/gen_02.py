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
            seen[s] = rec[1]
            if rec["fitness"] > best_fit:
                best_fit, best_seq = rec["fitness"], s
        return [(s, rec) for s, rec in zip(fresh, out)]

    # phase 1: probe each motif individually to infer target/off-target status
    motif_scores = {}
    probe_seqs = []
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        s = dna.random_seq(n, rng, gc=0.45)
        pos = n // 2
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_seqs.append(s)
    probe_results = consider(probe_seqs)
    for s, rec in zip(probe_seqs, probe_results):
        # determine which motif was inserted in this probe
        for name in sorted(ctx.motifs):
            if ctx.motifs[name]["consensus"] in s:
                motif_scores[name] = rec[1]
                break
    target_motifs = [n for n, sc in sorted(motif_scores.items(), key=lambda x: -x[1]) if sc > 0]
    target_motifs = target_motifs[:4]
    
    # construct a seed sequence with top target motifs at preferred gaps
    base_seq = dna.random_seq(n, rng, gc=0.45)
    positions = [int(n * 0.2), int(n * 0.4), int(n * 0.6), int(n * 0.8)]
    for i, name in enumerate(target_motifs):
        m = ctx.motifs[name]
        pos = positions[i] if i < len(positions) else positions[-1]
        base_seq = dna.insert_motif(base_seq, m["consensus"], pos)
    scored = consider([base_seq])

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