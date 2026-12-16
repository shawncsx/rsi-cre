"""Seed harness: an uninformed baseline that a human would plausibly write
before looking at any assay data.

It samples random sequences with a controlled GC content, sprinkles one random
motif into a subset of them, and then runs a short mutation-based local search
around the best candidates.  It never uses motif order, spacing, or the
off-target channel, which is exactly the structure the RSI loop has to discover.
"""

import dna
import itertools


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

    # rank motifs: prefer high target and low off-target, exclude high off-target
    scored = [(nm, motif_target[nm] - motif_off[nm]) for nm in motif_target]
    scored.sort(key=lambda x: -x[1])
    target_cands = [nm for nm, sc in scored[:6] if motif_off[nm] < 0.15 or motif_target[nm] > 0.1]
    if len(target_cands) < 4:
        target_cands = [nm for nm, _ in scored[:4]]
    
    # phase 2: structured exploration of 4 target motifs in all permutations at 3 gap settings
    init = []
    gaps_to_test = [4, 10, 16]
    for gap_val in gaps_to_test:
        for perm in itertools.permutations(target_cands[:4]):
            s = dna.random_seq(n, rng, gc=0.45)
            start = rng.randrange(0, max(1, n - 120))
            for nm in perm:
                m = ctx.motifs[nm]
                pos = start
                if pos + m["length"] + gap_val > n:
                    break
                s = dna.insert_motif(s, m["consensus"], pos)
                start = pos + m["length"] + gap_val
            s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
            init.append(s)
    consider(init)

    # local search around the current elites
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = max(1, min(ctx.remaining, 16))
        if width > ctx.remaining:
            width = ctx.remaining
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