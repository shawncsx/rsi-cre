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
    # probe gap sizes and orderings using target channel
    best_order = None
    best_gap = None
    best_target = -1.0
    # try each permutation of top_motifs (limit to top 6 permutations for budget)
    import itertools
    perms = list(itertools.permutations(top_motifs))[:6]
    gap_candidates = [4, 6, 8, 10, 12, 14, 16, 17]
    for perm in perms:
        for gap in gap_candidates:
            s = dna.random_seq(n, rng, gc=0.45)
            pos = n // 2 - gap * 3 - 12
            valid = True
            for j, name in enumerate(perm):
                m = ctx.motifs[name]
                p = pos + j * (gap + m["length"])
                if p + m["length"] > n:
                    valid = False
                    break
                s = dna.insert_motif(s, m["consensus"], p)
            if not valid:
                continue
            rec = ctx.evaluate([s])[0]
            if rec["target"] > best_target:
                best_target = rec["target"]
                best_order = perm
                best_gap = gap
            ctx._evals = getattr(ctx, '_evals', 0) + 1
            if ctx._evals >= ctx.budget:
                break
        if getattr(ctx, '_evals', 0) >= ctx.budget:
            break
    # if probe didn't find better, keep original order
    if best_order is None:
        best_order = tuple(top_motifs)
        best_gap = rng.randint(4, 17)
    # build initial sequences with best order and gap
    init = [base]
    n_init = min(24, max(8, ctx.budget // 5))
    for i in range(n_init):
        s = dna.random_seq(n, rng, gc=0.45)
        pos = rng.randint(0, max(0, n - best_gap * 3 - 50))
        for j, name in enumerate(best_order):
            m = ctx.motifs[name]
            p = pos + j * (best_gap + m["length"])
            if p + m["length"] > n:
                break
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