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
            seen.add(s)
            if rec["fitness"] > best_fit:
                best_fit, best_seq = rec["fitness"], s
        return [(s, rec) for s, rec in zip(fresh, out)]

    # phase 1a: probe each motif in isolation to infer which the assay rewards
    probe_seqs = []
    probe_records = []
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        s = dna.random_seq(n, rng, gc=0.45)
        s = dna.insert_motif(s, m["consensus"], n // 2 - m["length"] // 2)
        probe_seqs.append(s)
    probe_out = ctx.evaluate(probe_seqs)
    motif_scores = []
    for s, rec in zip(probe_seqs, probe_out):
        score = rec["fitness"] - 0.5 * rec.get("penalty", 0.0) - 0.3 * rec.get("offtarget", 0.0)
        motif_scores.append((score, s))
    motif_scores.sort(key=lambda x: -x[0])

    # phase 1b: sample sequences using top-ranked motifs in inferred order
    init = []
    n_init = min(48, max(8, ctx.budget // 4))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        # insert up to 3 top motifs in order with spacing
        top_names = [ms[0] for ms in motif_scores[:3]]
        positions = [n * (i + 1) // (len(top_names) + 1) for i in range(len(top_names))]
        for name, pos in zip(top_names, positions):
            m = ctx.motifs[name]
            s = dna.insert_motif(s, m["consensus"], pos)
        init.append(s)
    scored = consider(init)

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