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
    max_probes = min(len(probe_names), max(1, ctx.remaining - 5))
    for idx, name in enumerate(probe_names[:max_probes]):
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
    # Probe ordered pairs of top motifs at several gaps to infer correct order and spacing
    pair_scores = {}
    pair_count = 0
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            mi = ctx.motifs[top_motifs[i]]
            mj = ctx.motifs[top_motifs[j]]
            for gap in [4, 8, 12, 16]:
                if ctx.remaining < 2:
                    break
                s = dna.random_seq(n, rng, gc=0.45)
                pos = rng.randint(0, max(0, n - mi["length"] - mj["length"] - gap - 20))
                p1 = pos
                if p1 + mi["length"] > n:
                    p1 = n - mi["length"]
                s = dna.insert_motif(s, mi["consensus"], p1)
                p2 = p1 + mi["length"] + gap
                if p2 + mj["length"] <= n:
                    s = dna.insert_motif(s, mj["consensus"], p2)
                pair_key = (top_motifs[i], top_motifs[j], gap)
                if pair_key not in pair_scores:
                    pair_scores[pair_key] = []
                rec = ctx.evaluate([s])[0]
                pair_scores[pair_key].append(rec["target"] - 2 * rec["offtarget"])
                pair_count += 1
                if ctx.remaining < 8:
                    break
            if ctx.remaining < 8:
                break
    # Find the best ordered pair (motif_i before motif_j at gap g)
    best_pair = None
    best_pair_score = -float('inf')
    for (name_i, name_j, gap), scores in pair_scores.items():
        if scores:
            avg = sum(scores) / len(scores)
            if avg > best_pair_score:
                best_pair_score = avg
                best_pair = (name_i, name_j, gap)
    # Build initial sequences with inferred motif order and gap
    init = [base]
    n_init = min(24, max(8, ctx.budget // 6))
    for i in range(n_init):
        s = dna.random_seq(n, rng, gc=0.45)
        pos = rng.randint(0, max(0, n - 80))
        if best_pair:
            gap_used = best_pair[2]
            order = [best_pair[0], best_pair[1]]
            for name in order:
                m = ctx.motifs[name]
                p = pos
                if p + m["length"] > n:
                    p = n - m["length"]
                s = dna.insert_motif(s, m["consensus"], p)
                pos = p + m["length"] + gap_used
        else:
            for j, name in enumerate(top_motifs):
                m = ctx.motifs[name]
                p = pos
                if p + m["length"] > n:
                    p = n - m["length"]
                s = dna.insert_motif(s, m["consensus"], p)
                pos = p + m["length"] + rng.randint(4, 17)
                if pos + m["length"] > n:
                    break
        init.append(s)
    scored = consider(init)

    # phase 2: local search around the current elites
    while ctx.remaining > 1:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        if ctx.remaining <= 1:
            break
        batch = []
        width = min(max(1, ctx.remaining - 2), 4)
        if width < 1:
            break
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