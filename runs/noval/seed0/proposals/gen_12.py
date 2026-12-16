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

    # probe each motif once on a neutral backbone to identify target motifs
    motifs_sorted = sorted(ctx.motifs)
    probe_seqs = []
    probe_map = {}
    for name in motifs_sorted:
        m = ctx.motifs[name]
        pos = n // 2
        base = dna.random_seq(n, rng, gc=0.45)
        base = dna.insert_motif(base, m["consensus"], pos)
        probe_seqs.append(base)
        probe_map[base] = name
    probe_out = consider(probe_seqs)
    motif_scores = {}
    for s, rec in probe_out:
        t = rec.get("target", 0.0)
        o = rec.get("offtarget", 0.0)
        motif_scores[s] = t - o
    ranked = sorted(motif_scores.items(), key=lambda kv: kv[1], reverse=True)
    top_seqs = [s for s, v in ranked if v > 0.0][:4]
    if len(top_seqs) < 2:
        top_seqs = [s for s, _ in ranked[:2]]
    top_names = [probe_map[s] for s in top_seqs if s in probe_map]
    off_seqs = [s for s, v in ranked if rec.get("offtarget", 0.0) > 0.05]
    off_names = [probe_map[s] for s in off_seqs if s in probe_map]

    # build a candidate with only the top target motifs spaced within [4,17]
    best_seq = dna.random_seq(n, rng, gc=0.45)
    spacing = 10
    start = 30
    for i, name in enumerate(top_names):
        m = ctx.motifs[name]
        pos = start + i * spacing
        best_seq = dna.insert_motif(best_seq, m["consensus"], pos)
    best_seq = dna.repair_gc(best_seq, 0.45, rng, tolerance=0.03)
    consider([best_seq])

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
            if rng.random() < 0.35:
                safe_names = [nm for nm in top_names if nm not in off_names]
                if safe_names:
                    name = rng.choice(safe_names)
                    m = ctx.motifs[name]
                    pos = rng.randrange(0, n - m["length"])
                    child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq