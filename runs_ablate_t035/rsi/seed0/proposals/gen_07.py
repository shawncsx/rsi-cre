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
            seen[s] = rec
            if rec.get("fitness", -1.0) > best_fit:
                best_fit, best_seq = rec.get("fitness", -1.0), s
        return [(s, rec) for s, rec in zip(fresh, out)]

    # phase 1: probe each motif individually to estimate target/offtarget contribution
    probe_seqs = []
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        gc = 0.45
        s = dna.random_seq(n, rng, gc=gc)
        pos = rng.randrange(0, n - m["length"])
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_seqs.append((name, s))
    probe_scored = consider([s for _, s in probe_seqs])
    # compute mean target/offtarget per motif
    motif_stats = {name: {"target": 0.0, "offtarget": 0.0, "n": 0} for name in ctx.motifs}
    for idx, ((name, s), rec) in enumerate(zip(probe_seqs, probe_scored)):
        motif_stats[name]["target"] += rec.get("target", 0.0)
        motif_stats[name]["offtarget"] += rec.get("offtarget", 0.0)
        motif_stats[name]["n"] += 1
    for name in motif_stats:
        if motif_stats[name]["n"] > 0:
            motif_stats[name]["target"] /= motif_stats[name]["n"]
            motif_stats[name]["offtarget"] /= motif_stats[name]["n"]
        else:
            motif_stats[name]["target"] = 0.0
            motif_stats[name]["offtarget"] = 0.0
    # rank motifs by target - offtarget
    ranked = sorted(motif_stats.items(), key=lambda kv: kv[1]["target"] - kv[1]["offtarget"], reverse=True)
    top_motifs = [name for name, _ in ranked[:4]]

    # phase 2: local search around the current elites
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1].get("fitness", 0.0))[:8]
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