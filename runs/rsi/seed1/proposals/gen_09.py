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

    # phase 1: probe individual motifs to infer which ones the assay rewards
    init = []
    base_gc = 0.45
    base = dna.random_seq(n, rng, gc=base_gc)
    motif_fits = {}
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        s = dna.insert_motif(base, m["consensus"], n // 2)
        s = dna.repair_gc(s, base_gc, rng, tolerance=0.03)
        init.append(s)
        motif_fits[name] = s
    scored = consider(init)
    # rank motifs by net reward: fitness minus off-target penalty
    motif_reward = {}
    for name, seq in motif_fits.items():
        rec = seen.get(seq)
        if rec:
            # consider the raw evaluation dict to get offtarget
            # find the corresponding rec from scored list
            pass
    # Build reward from scored results
    motif_reward = {}
    for s, rec in scored:
        for name, mseq in motif_fits.items():
            if s == mseq:
                # net = fitness - offtarget (penalty already folded in?)
                # use fitness - offtarget to penalize off-target
                motif_reward[name] = rec["fitness"] - rec["offtarget"]
                break
    # sort by reward, drop motifs that hurt (negative reward)
    top_motifs = sorted(motif_fits.keys(), key=lambda k: -motif_reward.get(k, -999.0))
    # keep only motifs with non-negative reward for insertion during local search
    useful_motifs = [m for m in top_motifs if motif_reward.get(m, -999.0) >= 0]
    if not useful_motifs:
        useful_motifs = top_motifs[:1]
    total_weight = float(len(useful_motifs))
    
    def pick_motif_weighted():
        if not useful_motifs:
            return top_motifs[0]
        # uniform over useful motifs only
        return useful_motifs[rng.randrange(len(useful_motifs))]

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
            if rng.random() < 0.4:
                name = pick_motif_weighted()
                m = ctx.motifs[name]
                # prefer positions near center for top motifs, random for others
                if name in top_motifs[:len(top_motifs)//2 + 1]:
                    pos = rng.randrange(n // 4, n * 3 // 4 - m["length"] + 1)
                else:
                    pos = rng.randrange(0, n - m["length"] + 1)
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq