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
    candidates = sorted(motif_scores, key=motif_scores.get, reverse=True)[:4]
    # Probe all permutations of the top 4 candidates to infer the correct relative order
    import itertools
    target_order = None
    max_target_score = -10.0
    probe_base = dna.random_seq(n, rng, gc=0.45)
    evals_spent = 0
    perm_limit = min(len(list(itertools.permutations(candidates))), max(1, ctx.remaining // 2))
    for perm in itertools.permutations(candidates):
        if evals_spent >= perm_limit: break
        s = probe_base
        pos = n // 4
        for j, name in enumerate(perm):
            m = ctx.motifs[name]
            if pos + m["length"] > n:
                break
            s = dna.insert_motif(s, m["consensus"], pos)
            pos += m["length"] + 10 # Preferred gap
        if len(s) != n: continue
        if s in seen:
            target_score = seen[s]
        else:
            rec = ctx.evaluate([s])[0]
            seen[s] = rec["fitness"]
            if rec["fitness"] > best_fit:
                best_fit, best_seq = rec["fitness"], s
            target_score = rec["target"]
        if target_score > max_target_score:
            max_target_score = target_score
            target_order = perm
    if target_order is None:
        target_order = candidates
    # build initial sequences with top target motifs inserted in order with preferred gaps
    init = [base]
    n_init = min(16, max(8, ctx.budget // 8))
    gap = rng.randint(4, 17)
    for i in range(n_init):
        s = dna.random_seq(n, rng, gc=0.45)
        # place motifs in a relative order with preferred gaps
        pos = rng.randint(0, max(0, n - gap*3 - 50))
        for j, name in enumerate(target_order):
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
    if ctx.remaining > 0:
        scored = consider(init[:min(len(init), ctx.remaining)])
    else:
        scored = []

    # phase 2: local search around the current elites
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:4]
        if not pool:
            break
        # Limit batch size to remaining budget to avoid overshooting
        width = min(ctx.remaining, 4)
        if width <= 0:
            break
        batch = []
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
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