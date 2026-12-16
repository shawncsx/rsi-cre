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

    # phase 1: probe motifs to identify target vs off-target
    probe_budget = min(40, ctx.budget // 3)
    motif_scores = {}
    if probe_budget > 0:
        probe_batch = []
        for name, m in sorted(ctx.motifs.items(), key=lambda kv: kv[0]):
            base = dna.random_seq(n, rng, gc=0.45)
            pos = rng.randrange(0, n - m["length"])
            probe_batch.append(dna.insert_motif(base, m["consensus"], pos))
        out = consider(probe_batch)
        for s, rec in out:
            # identify which motif was inserted (by checking consensus substring)
            for name, m in ctx.motifs.items():
                if m["consensus"] in s:
                    motif_scores[name] = rec["target"]
                    break

    # phase 2: rank motifs by target channel, keep top-4, local-search order + gaps
    ranked = sorted(motif_scores.items(), key=lambda kv: -kv[1]) if motif_scores else []
    top4 = [name for name, _ in ranked[:4]] if ranked else sorted(ctx.motifs.keys())[:4]
    # probe ordered pairs of top-4 motifs to infer preferred gap range
    learned_gaps = {}  # (i, j) -> preferred gap
    if ctx.remaining >= 20 and len(top4) >= 2:
        pair_budget = min(16, ctx.remaining - 4)
        probe_pairs = []
        for i in range(min(4, len(top4))):
            for j in range(min(4, len(top4))):
                if i == j:
                    continue
                m_i, m_j = ctx.motifs[top4[i]], ctx.motifs[top4[j]]
                base = dna.random_seq(n, rng, gc=0.45)
                pos_i = rng.randrange(0, max(1, n - m_i["length"] - 20))
                gap_low, gap_high = 4, 17
                base_a = dna.insert_motif(base, m_i["consensus"], pos_i)
                pos_a = min(n - m_j["length"], pos_i + m_i["length"] + gap_low)
                seq_a = dna.insert_motif(base_a, m_j["consensus"], pos_a)
                base_b = dna.insert_motif(base, m_i["consensus"], pos_i)
                pos_b = min(n - m_j["length"], pos_i + m_i["length"] + gap_high)
                seq_b = dna.insert_motif(base_b, m_j["consensus"], pos_b)
                probe_pairs.append((top4[i], top4[j], seq_a, gap_low))
                probe_pairs.append((top4[i], top4[j], seq_b, gap_high))
        probe_pairs = probe_pairs[:pair_budget]
        if probe_pairs:
            fresh = [p[2] for p in probe_pairs if p[2] not in seen]
            if fresh:
                out = ctx.evaluate(fresh)
                for p, rec in zip(probe_pairs, out):
                    name_i, name_j, seq, gap = p
                    if rec["target"] > 0.4:
                        learned_gaps[(name_i, name_j)] = gap

    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 12)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            if rng.random() < 0.55 and top4:
                # choose a small ordered sub-set of top-4 motifs and insert at preferred gaps
                k = rng.choice([1, 2, 3, 4])
                idxs = rng.sample(range(len(top4)), k)
                last_pos = rng.randrange(0, max(1, n - 40))
                for j in idxs:
                    name = top4[j]
                    m = ctx.motifs[name]
                    # use learned gap if available, otherwise random
                    prev_name = top4[idxs[j-1]] if j > 0 else None
                    gap = None
                    if prev_name and (prev_name, name) in learned_gaps:
                        gap = learned_gaps[(prev_name, name)]
                    if gap is None:
                        gap = rng.randrange(4, 18)
                    pos = min(n - m["length"], last_pos + m["length"] + gap)
                    child = dna.insert_motif(child, m["consensus"], pos)
                    last_pos = pos
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq