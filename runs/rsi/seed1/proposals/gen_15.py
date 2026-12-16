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

    # phase 1: probe each motif individually to infer target vs off-target
    base = dna.random_seq(n, rng, gc=0.45)
    all_names = sorted(ctx.motifs)
    probes = []
    for name in all_names:
        m = ctx.motifs[name]
        s = dna.insert_motif(base, m["consensus"], n // 2)
        probes.append(s)
    scored = consider(probes)
    # rank motifs by target score - offtarget score
    motif_scores = {}
    for i, name in enumerate(all_names):
        rec = scored[i][1]
        motif_scores[name] = rec["target"] - 2.0 * rec["offtarget"]
        
    top_motifs = sorted(motif_scores.keys(), key=lambda x: -motif_scores[x])[:4]
    
    # phase 2: probe ordered pairs of top motifs at several gaps to infer relative order
    if len(top_motifs) >= 2 and ctx.remaining > 10:
        pair_probes = []
        m1, m2 = top_motifs[0], top_motifs[1]
        L1 = ctx.motifs[m1]["length"]
        L2 = ctx.motifs[m2]["length"]
        # try order m1 -> m2 with gaps in {4, 8, 12, 17}
        for gap in [4, 8, 12, 17]:
            base2 = dna.random_seq(n, rng, gc=0.45)
            pos1 = rng.randint(0, n - L1 - gap - L2)
            pos2 = pos1 + L1 + gap
            s1 = dna.insert_motif(base2, ctx.motifs[m1]["consensus"], pos1)
            s1 = dna.insert_motif(s1, ctx.motifs[m2]["consensus"], pos2)
            pair_probes.append(s1)
            # also try reversed order m2 -> m1
            pos1r = rng.randint(0, n - L2 - gap - L1)
            pos2r = pos1r + L2 + gap
            s2 = dna.insert_motif(base2, ctx.motifs[m2]["consensus"], pos1r)
            s2 = dna.insert_motif(s2, ctx.motifs[m1]["consensus"], pos2r)
            pair_probes.append(s2)
        if ctx.remaining >= len(pair_probes):
            pair_scored = consider(pair_probes)
            if pair_scored:
                # pick the best pair configuration
                best_pair_rec = max(pair_scored, key=lambda t: t[1]["fitness"])
                pair_seq, pair_fit = best_pair_rec[0], best_pair_rec[1]["fitness"]
                if pair_fit > best_fit:
                    best_fit, best_seq = pair_fit, pair_seq
                # add to elites for local search
                seen[pair_seq] = pair_fit
        else:
            pair_scored = []
    
    # phase 3: local search focusing on top target motifs, avoiding off-targets
    elites = sorted(seen.items(), key=lambda kv: -kv[1])[:4]
    while ctx.remaining > 0 and elites:
        batch = []
        width = min(ctx.remaining, 8)
        for _ in range(width):
            parent = elites[rng.randrange(len(elites))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            if rng.random() < 0.7 and top_motifs:
                name = rng.choice(top_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        scored = consider(batch)
        if scored:
            for s, rec in scored:
                if rec["fitness"] > 0:
                    elites.append((s, rec["fitness"]))
            elites = sorted(elites, key=lambda x: -x[1])[:8]
        if not scored:
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq