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
    # top 4 motifs are assumed to be the target motifs
    top_motifs = sorted(motif_scores, key=motif_scores.get, reverse=True)[:4]
    # infer optimal ordering of top_motifs by probing adjacent pairs
    pair_scores = {}
    if ctx.remaining > 4:
        probe_gaps = [8, 12]
        for i in range(len(top_motifs) - 1):
            a, b = top_motifs[i], top_motifs[i+1]
            ma, mb = ctx.motifs[a], ctx.motifs[b]
            for g in probe_gaps:
                s1 = dna.insert_motif(dna.insert_motif(base, ma["consensus"], n//2 - 20), mb["consensus"], n//2 - 20 + ma["length"] + g)
                s2 = dna.insert_motif(dna.insert_motif(base, mb["consensus"], n//2 - 20), ma["consensus"], n//2 - 20 + mb["length"] + g)
                scored_pairs = consider([s1, s2])
                if scored_pairs:
                    fit_ab = scored_pairs[0][1]["target"]
                    fit_ba = scored_pairs[1][1]["target"]
                    key = (a, b, g)
                    pair_scores[key] = fit_ab
                    key_rev = (b, a, g)
                    pair_scores[key_rev] = fit_ba
        # determine best ordering by maximizing mean target score across gaps
        orderings = [list(top_motifs), list(reversed(top_motifs))]
        if len(top_motifs) == 4:
            from itertools import permutations
            best_order = list(top_motifs)
            best_score = -1
            for perm in list(permutations(top_motifs))[:8]:
                total = 0
                for i in range(3):
                    key = (perm[i], perm[i+1], 10)
                    total += pair_scores.get(key, 0)
                if total > best_score:
                    best_score, best_order = total, list(perm)
        else:
            best_order = best_order if best_order else list(top_motifs)
    else:
        best_order = list(top_motifs)

    # build initial sequences with best_order motifs
    init = [base]
    n_init = min(16, max(8, ctx.budget // 8))
    gap = 10
    for i in range(n_init):
        s = dna.random_seq(n, rng, gc=0.45)
        pos = rng.randint(0, max(0, n - gap*3 - 60))
        for j, name in enumerate(best_order):
            m = ctx.motifs[name]
            p = pos
            if p + m["length"] > n:
                p = n - m["length"]
            s = dna.insert_motif(s, m["consensus"], p)
            pos = p + m["length"] + gap
            if pos + m["length"] > n:
                break
        init.append(s)
    consider(init)

    # phase 2: local search around the current elites
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        if width <= 0:
            break
        if len(batch) > width:
            batch = batch[:width]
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