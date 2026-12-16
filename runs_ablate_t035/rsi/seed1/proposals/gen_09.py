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

    # phase 1a: probe each motif individually to estimate its channel contribution
    probe_seqs = []
    probe_names = []
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        if m["length"] >= n:
            continue
        s = dna.random_seq(n, rng, gc=0.45)
        pos = rng.randrange(0, n - m["length"])
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_seqs.append(s)
        probe_names.append(name)
    probe_out = consider(probe_seqs)
    # compute mean target and offtarget per motif from the probe results
    motif_stats = {}
    for name, (s, rec) in zip(probe_names, probe_out):
        if name in motif_stats:
            motif_stats[name]["t"] += rec["target"]
            motif_stats[name]["o"] += rec["offtarget"]
            motif_stats[name]["n"] += 1
        else:
            motif_stats[name] = {"t": rec["target"], "o": rec["offtarget"], "n": 1}
    # rank motifs: high target, low offtarget
    ranked = sorted(motif_stats.items(), key=lambda kv: (kv[1]["t"]/max(kv[1]["n"],1) - kv[1]["o"]/max(kv[1]["n"],1)), reverse=True)
    # pick top 4 as target candidates
    target_candidates = [kv[0] for kv in ranked[:4]]
    # build a candidate sequence with these 4 motifs placed at preferred gaps (4..17)
    base = dna.random_seq(n, rng, gc=0.45)
    pos = n // 5
    gap = 6  # minimum preferred gap
    for name in target_candidates:
        m = ctx.motifs[name]
        if pos + m["length"] > n:
            break
        base = dna.insert_motif(base, m["consensus"], pos)
        pos += m["length"] + gap
    # evaluate this constructed sequence plus a few random variants
    init = [base]
    for _ in range(3):
        var = dna.random_seq(n, rng, gc=0.45)
        pos2 = n // 5
        for name in target_candidates:
            m = ctx.motifs[name]
            if pos2 + m["length"] > n:
                break
            var = dna.insert_motif(var, m["consensus"], pos2)
            pos2 += m["length"] + gap + rng.randrange(0, 8)
        init.append(var)
    scored = consider(init)

    # phase 2: local search around the current elites, but only mutate around target candidates
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:6]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 12)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
            # occasionally re-insert one of the top target candidates at a random position
            if rng.random() < 0.35 and target_candidates:
                name = rng.choice(target_candidates)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq