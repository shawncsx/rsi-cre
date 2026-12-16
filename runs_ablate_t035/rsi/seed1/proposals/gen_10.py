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

    # phase 1: probe each motif individually to identify target candidates
    motif_names = sorted(ctx.motifs.keys())
    probe_batch = []
    base_seq = dna.random_seq(n, rng, gc=0.45)
    for name in motif_names:
        m = ctx.motifs[name]
        s = dna.insert_motif(base_seq, m["consensus"], n // 2)
        probe_batch.append(s)
    probe_results = consider(probe_batch)
    
    # rank motifs by target score, penalize offtarget
    motif_scores = {}
    for s, rec in probe_results:
        for name in motif_names:
            if dna.find_sites(s, ctx.motifs[name]["pwm"], 0.5):
                motif_scores[name] = (rec["target"], rec["offtarget"])
                break
    ranked_motifs = sorted(motif_scores.items(), key=lambda x: x[1][0] - 0.5*x[1][1], reverse=True)[:4]
    target_motifs = [name for name, _ in ranked_motifs]
    
    # phase 2: insert target motifs in order with varied gaps
    init = []
    n_init = min(48, max(8, ctx.budget // 3))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        # insert target motifs in order with random gaps
        pos = rng.randrange(0, n // 2)
        for name in target_motifs:
            m = ctx.motifs[name]
            if pos + m["length"] < n:
                s = dna.insert_motif(s, m["consensus"], pos)
                gap = rng.randint(4, 17)
                pos = pos + m["length"] + gap
        # add one random motif from remaining
        remaining = [x for x in motif_names if x not in target_motifs]
        if remaining and rng.random() < 0.3:
            name = rng.choice(remaining)
            m = ctx.motifs[name]
            p = rng.randrange(0, n - m["length"])
            s = dna.insert_motif(s, m["consensus"], p)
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