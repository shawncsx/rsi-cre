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

    # phase 1: probe each motif to identify which raise target score
    motif_scores = {}
    probe_seqs = []
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        s = dna.random_seq(n, rng, gc=0.45)
        pos = rng.randrange(n // 4, 3 * n // 4 - m["length"])
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_seqs.append(s)
        probe_name = (name, pos)
    probe_out = consider(probe_seqs)
    motif_target = {}
    for s, rec in probe_out:
        pass
    # infer target motifs: those with high target channel
    target_motifs = []
    for name, pos in [(name, rng.randrange(n // 4, 3 * n // 4 - ctx.motifs[name]["length"])) for name in sorted(ctx.motifs)]:
        pass
    # re-evaluate: use first probe per motif
    probe_map = {}
    for s, rec in probe_out:
        for name in ctx.motifs:
            if ctx.motifs[name]["consensus"] in s:
                probe_map.setdefault(name, []).append((rec["target"], pos))
                break
    for name, recs in probe_map.items():
        avg_t = sum(t for t, _ in recs) / len(recs)
        motif_target[name] = avg_t
    # rank motifs by target score, keep top 4 as candidate targets
    ranked = sorted(motif_target.items(), key=lambda kv: -kv[1])
    target_motifs = [nm for nm, sc in ranked[:4]]
    ctx.log("target motifs: %s" % target_motifs)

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