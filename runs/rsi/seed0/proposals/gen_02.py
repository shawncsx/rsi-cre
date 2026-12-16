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

    # phase 1: probe each motif individually to identify target vs off-target
    motif_names = sorted(ctx.motifs.keys())
    motif_probe = {}  # name -> (target, offtarget, fitness)
    probe_seqs = []
    for name in motif_names:
        m = ctx.motifs[name]
        s = dna.random_seq(n, rng, gc=0.45)
        pos = n // 2 - m["length"] // 2
        s = dna.insert_motif(s, m["consensus"], pos)
        s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
        probe_seqs.append((name, s))
    probe_out = consider([s for _, s in probe_seqs])
    for (name, s), (rec_s, rec) in zip(probe_seqs, probe_out):
        motif_probe[name] = (rec["target"], rec["offtarget"], rec["fitness"])

    # rank motifs: high target, low offtarget
    target_candidates = sorted(
        motif_probe, key=lambda nm: (-motif_probe[nm][0], motif_probe[nm][1])
    )
    # keep top ~4 as likely target motifs
    n_targets = 4
    target_names = target_candidates[:n_targets]
    ctx.log("target motifs: %s" % target_names)

    # phase 2: local search around the current elites
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        if width <= 0:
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