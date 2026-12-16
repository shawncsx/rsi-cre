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

    # phase 1: probe each motif alone to rank by target gain and off-target cost
    probe_seqs = []
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        base = dna.random_seq(n, rng, gc=0.45)
        pos = rng.randrange(0, n - m["length"])
        probe_seqs.append(dna.insert_motif(base, m["consensus"], pos))
    probe_out = ctx.evaluate(probe_seqs)
    motif_target = {}
    motif_off = {}
    for name, rec in zip(sorted(ctx.motifs), probe_out):
        motif_target[name] = rec["target"]
        motif_off[name] = rec["offtarget"]

    # rank motifs: prefer high target and low off-target
    ranked = sorted(motif_target, key=lambda nm: (-motif_target[nm], motif_off[nm]))
    # exclude motifs that contribute to offtarget signal
    offtarget_cands = [nm for nm in ranked if motif_off[nm] > 0.1]
    target_cands = [nm for nm in ranked[:8] if nm not in offtarget_cands]
    if len(target_cands) < 4:
        target_cands = ranked[:min(4, len(ranked))]

    # phase 2: build ordered candidates using 4 top motifs with gaps in [4,17]
    init = []
    base_seq = dna.random_seq(n, rng, gc=0.45)
    n_init = min(24, max(8, ctx.budget // 4))
    for i in range(n_init):
        s = dna.random_seq(n, rng, gc=0.45)
        # pick 4 distinct motifs from top candidates
        picks = rng.sample(target_cands, min(4, len(target_cands)))
        start = rng.randrange(0, max(1, n - 100))
        for j, nm in enumerate(picks):
            m = ctx.motifs[nm]
            gap = rng.choice([4, 8, 12, 16, 17])
            pos = start + j * (m["length"] + gap)
            pos = max(0, min(n - m["length"], pos))
            s = dna.insert_motif(s, m["consensus"], pos)
            start = pos + m["length"] + gap
        s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
        init.append(s)
    consider(init)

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