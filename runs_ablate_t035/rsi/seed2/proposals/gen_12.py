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
    offtarget_scores = {}
    base_target = 0.0
    base_offtarget = 0.0
    for s, rec in scored:
        name = probe_map.get(s)
        if name is None:
            base_target = rec["target"]
            base_offtarget = rec["offtarget"]
        else:
            motif_scores[name] = rec["target"] - base_target
            offtarget_scores[name] = rec["offtarget"] - base_offtarget
    # target motifs: high target contribution, low off-target
    # off-target motifs: high off-target contribution
    target_motifs = [name for name in probe_names if motif_scores.get(name, 0) > 0.05 and offtarget_scores.get(name, 0) < 0.02]
    if len(target_motifs) < 4:
        # fallback: top by target score
        target_motifs = sorted(motif_scores, key=motif_scores.get, reverse=True)[:4]
    # probe ordered combinations with gaps to infer optimal spacing
    best_combo = None
    best_combo_fit = -1.0
    if ctx.remaining > 16:
        gap_candidates = [6, 10, 14]
        for gap in gap_candidates:
            combo = dna.random_seq(n, rng, gc=0.45)
            pos = n // 4
            for name in target_motifs:
                m = ctx.motifs[name]
                if pos + m["length"] > n:
                    break
                combo = dna.insert_motif(combo, m["consensus"], pos)
                pos += m["length"] + gap
            combo = dna.repair_gc(combo, 0.45, rng, tolerance=0.02)
            recs = consider([combo])
            if recs:
                rec = recs[0][1]
                combo_fit = rec["target"] - 2 * rec["offtarget"]
                if combo_fit > best_combo_fit:
                    best_combo_fit = combo_fit
                    best_combo = combo
    # if we found a good combo, use it as seed for local search
    if best_combo and best_combo_fit > best_fit:
        best_seq = best_combo
        best_fit = best_combo_fit
        seen[best_seq] = best_fit
    # build initial sequences with top target motifs inserted in order with preferred gaps
    init = [base]
    n_init = min(32, max(12, ctx.budget // 4))
    gap = rng.randint(4, 17)
    for i in range(n_init):
        s = dna.random_seq(n, rng, gc=0.45)
        # place motifs in a relative order with preferred gaps
        pos = rng.randint(0, max(0, n - gap*3 - 50))
        for j, name in enumerate(target_motifs):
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

    # phase 2: local search around the current elites, preserving target motifs
    target_set = set(target_motifs)
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:6]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 8)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
            # prefer inserting target motifs in valid positions
            if rng.random() < 0.4:
                available_targets = [t for t in target_motifs if ctx.motifs[t]["length"] <= n]
                if available_targets:
                    name = rng.choice(available_targets)
                    m = ctx.motifs[name]
                    pos = rng.randrange(0, n - m["length"])
                    child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.02)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq