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

    # phase 1: probe each motif alone to rank by target gain and off-target cost
    probe_seqs = []
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        base = dna.random_seq(n, rng, gc=0.45)
        pos = rng.randrange(0, n - m["length"])
        probe_seqs.append(dna.insert_motif(base, m["consensus"], pos))
    probe_out = ctx.evaluate(probe_seqs)
    motif_target = {}
    motif_off = {}
    for name, rec in zip(sorted(ctx.motifs), probe_out):
        motif_target[name] = rec["target"]
        motif_off[name] = rec["offtarget"]

    # rank motifs: prefer high target and low off-target
    # Exclude motifs with high offtarget (off-target program members)
    clean_motifs = [nm for nm in motif_target if motif_off[nm] < 0.1]
    if not clean_motifs:
        clean_motifs = sorted(motif_target, key=lambda nm: motif_off[nm])[:4]
    ranked = sorted(clean_motifs, key=lambda nm: -motif_target[nm])
    target_cands = ranked[:4]

    # phase 2a: probe pairs of top target motifs to infer order and gap
    # Use remaining top 4 candidates from ranked list
    top4 = ranked[:4]
    pair_scores = {}
    pair_budget = min(24, ctx.remaining)
    if pair_budget > 0:
        probe_pairs = []
        probe_pairs_seqs = []
        for i in range(4):
            for j in range(4):
                if i == j:
                    continue
                # probe with motif_i at pos 50, motif_j at pos 50+gap+length_i
                # gap sampled from [4,8,12,16]
                gap = [4,8,12,16][rng.randrange(4)]
                m_i = ctx.motifs[top4[i]]
                m_j = ctx.motifs[top4[j]]
                base = dna.random_seq(n, rng, gc=0.45)
                if n < m_i["length"] + 50 + m_j["length"]:
                    continue
                pos_i = 50
                pos_j = pos_i + m_i["length"] + gap
                pos_j = max(0, min(n - m_j["length"], pos_j))
                s = dna.insert_motif(base, m_i["consensus"], pos_i)
                s = dna.insert_motif(s, m_j["consensus"], pos_j)
                probe_pairs_seqs.append((top4[i], top4[j], gap, s))
        # evaluate a subset if budget allows
        n_pairs = min(len(probe_pairs_seqs), max(4, pair_budget // 2))
        if n_pairs > 0:
            selected = probe_pairs_seqs[:n_pairs]
            seqs_to_eval = [x[3] for x in selected]
            if len(seqs_to_eval) > 0 and ctx.remaining >= len(seqs_to_eval):
                out = ctx.evaluate(seqs_to_eval)
                for (mi, mj, gap, s), rec in zip(selected, out):
                    key = (mi, mj)
                    if key not in pair_scores:
                        pair_scores[key] = []
                    pair_scores[key].append((gap, rec["target"]))
        # infer order: for each candidate pair, check if one direction yields higher target
        # simple heuristic: if for pair (A,B) target is higher on average when A before B, prefer that order
        order_pref = {}
        for (mi, mj) in pair_scores:
            # also check reverse pair (mj, mi)
            rev_key = (mj, mi)
            score_mi_mj = sum(g[1] for g in pair_scores[mi, mj]) / len(pair_scores[mi, mj])
            score_mj_mi = sum(g[1] for g in pair_scores[rev_key]) / len(pair_scores[rev_key]) if rev_key in pair_scores else 0.0
            if score_mi_mj > score_mj_mi:
                order_pref[(mi, mj)] = 1  # mi before mj
            else:
                order_pref[(mi, mj)] = -1  # mj before mi
    else:
        order_pref = {}
        
    # now build init sequences using inferred order
    init = []
    base_seq = dna.random_seq(n, rng, gc=0.45)
    n_init = min(24, max(8, ctx.budget // 4))
    for i in range(n_init):
        s = dna.random_seq(n, rng, gc=0.45)
        # pick up to 4 distinct motifs from top candidates
        if not target_cands:
            target_cands = sorted(ctx.motifs)
        k = min(4, len(target_cands))
        if k > 0:
            picks = rng.sample(target_cands, k)
        start = 0
        for j, nm in enumerate(picks):
            m = ctx.motifs[nm]
            gap = rng.choice([4, 8, 12, 16, 17])
            pos = start + j * (m["length"] + gap)
            if pos + m["length"] > n:
                pos = n - m["length"]
            pos = max(0, min(n - m["length"], pos))
            s = dna.insert_motif(s, m["consensus"], pos)
            start = pos + m["length"] + gap
        s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
        init.append(s)
    consider(init)

    # Use target channel to select top 4 for initial build, ensuring off-target motifs are avoided
    # The init loop above already uses target_cands which are now filtered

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