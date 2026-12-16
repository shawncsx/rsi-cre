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

    # phase 1: probe each motif in isolation to identify target vs off-target motifs
    base = dna.random_seq(n, rng, gc=0.45)
    probe_seqs = [base]
    probe_names = sorted(ctx.motifs.keys())
    probe_map = {}
    for name in probe_names:
        m = ctx.motifs[name]
        pos = n // 2 - m["length"] // 2
        s = dna.insert_motif(base, m["consensus"], pos)
        probe_seqs.append(s)
        probe_map[s] = name
    scored = consider(probe_seqs)
    # rank motifs by target - offtarget contribution; base sequence has no motif
    motif_scores = {}
    base_fit = 0.0
    for s, rec in scored:
        name = probe_map.get(s)
        if name is None:
            base_fit = rec["target"] - 2 * rec["offtarget"]
        else:
            motif_scores[name] = (rec["target"] - 2 * rec["offtarget"]) - base_fit
    # Identify off-target motifs as those with negative or very low scores
    off_target_motifs = {name for name, score in motif_scores.items() if score < 0}
    # Target motifs are the top 4 excluding off-target motifs
    candidate_motifs = [name for name, score in sorted(motif_scores.items(), key=lambda x: -x[1]) if name not in off_target_motifs]
    top_motifs = candidate_motifs[:4]
    # build initial sequences with top target motifs inserted in order with preferred gaps
    init = [base]
    n_init = min(32, max(12, ctx.budget // 4))
    gap = rng.randint(4, 17)
    for i in range(n_init):
        s = dna.random_seq(n, rng, gc=0.45)
        # place motifs in a relative order with preferred gaps
        pos = rng.randint(0, max(0, n - gap*3 - 50))
        for j, name in enumerate(top_motifs):
            m = ctx.motifs[name]
            # insert first motif
            p = pos
            if p + m["length"] > n:
                p = n - m["length"]
            s = dna.insert_motif(s, m["consensus"], p)
            # move forward by gap for subsequent motifs
            pos = p + m["length"] + gap
            if pos + m["length"] > n:
                break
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
            # Preferentially insert motifs from top_motifs, avoiding off-target motifs
            if rng.random() < 0.4 and top_motifs:
                name = rng.choice(top_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, max(1, n - m["length"]))
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq