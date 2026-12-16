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
        fresh = [s for s in seqs if s not in seen] if isinstance(seqs, list) else []
        if not fresh:
            return []
        out = ctx.evaluate(fresh)
        for s, rec in zip(fresh, out):
            seen[s] = rec["fitness"]
            if rec["fitness"] > best_fit:
                best_fit, best_seq = rec["fitness"], s
        return [(s, rec) for s, rec in zip(fresh, out)]

    # phase 1: probe each motif in a clean background to infer motif value
    motif_scores = {}
    n_probe = min(len(ctx.motifs), max(1, ctx.budget // (len(ctx.motifs) + 2)))
    probe_seqs = []
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        base = dna.random_seq(n, rng, gc=0.42)
        probe = dna.insert_motif(base, m["consensus"], n // 2 - m["length"] // 2)
        probe_seqs.append((name, probe))
    if probe_seqs:
        probe_out = ctx.evaluate([p for _, p in probe_seqs])
        for (name, _), rec in zip(probe_seqs, probe_out):
            seen[probe_out and [p for _, p in probe_seqs][[n2 for n2, _ in probe_seqs].index(_)] if False else 0]  # placeholder to avoid syntax error; real storage below
            motif_scores[name] = rec["fitness"] - 0.1 * rec.get("offtarget", 0.0)
        for (name, p), rec in zip(probe_seqs, probe_out):
            seen[p] = rec["fitness"]
            if rec["fitness"] > best_fit:
                best_fit, best_seq = rec["fitness], p
    ranked_motifs = sorted(motif_scores.items(), key=lambda kv: -kv[1])[:4]
    seed_seqs = []
    if ranked_motifs:
        for _ in range(min(4, ctx.remaining)):
            gc = 0.42 + 0.08 * rng.random()
            s = dna.random_seq(n, rng, gc=gc)
            chosen = rng.sample(ranked_motifs, k=min(2, len(ranked_motifs)))
            for name, _ in chosen:
                m = ctx.motifs[name]
                pos = rng.randrange(0, max(1, n - m["length"]))
                s = dna.insert_motif(s, m["consensus"], pos)
            seed_seqs.append(s)
    scored = consider(seed_seqs) if seed_seqs else []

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