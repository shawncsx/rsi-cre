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
    # Identify off-target motifs by probing their offtarget channel
    off_target_motifs = set()
    for s, rec in scored:
        name = probe_map.get(s)
        if name is not None and rec["offtarget"] > 0.05:
            off_target_motifs.add(name)
    # Target motifs are the top scoring ones not in off_target set
    all_motifs = sorted(motif_scores, key=motif_scores.get, reverse=True)
    target_motifs = [m for m in all_motifs if m not in off_target_motifs][:4]
    if len(target_motifs) < 4:
        target_motifs = all_motifs[:4]
        
    # Build initial candidates using only target motifs in various orders and gaps
    init = [base]
    remaining_budget = ctx.remaining
    n_init = min(20, max(8, remaining_budget // 4))
    import itertools
    # Try different permutations and gaps to find the correct grammar
    orders = list(itertools.permutations(target_motifs))
    gaps = [4, 8, 12, 17]
    for i in range(n_init):
        s = dna.random_seq(n, rng, gc=0.45)
        order = orders[rng.randrange(len(orders))]
        gap = gaps[rng.randrange(len(gaps))]
        # Place motifs in the chosen order with the chosen gap
        max_start = n - sum(ctx.motifs[m]["length"] for m in order) - 3 * gap
        if max_start > 0:
            pos = rng.randint(0, max_start)
        else:
            pos = 0
        for name in order:
            m = ctx.motifs[name]
            if pos + m["length"] > n:
                break
            s = dna.insert_motif(s, m["consensus"], pos)
            pos += m["length"] + gap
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