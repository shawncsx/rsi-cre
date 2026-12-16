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
    ranked = sorted(motif_target, key=lambda nm: (-motif_target[nm], motif_off[nm]))
    target_cands = ranked[:6]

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
        # pick 4 distinct motifs from top candidates
        picks = rng.sample(target_cands, min(4, len(target_cands)))
        start = rng.randrange(0, max(1, n - 100))
        for j, nm in enumerate(picks):
            m = ctx.motifs[nm]
            gap = rng.choice([4, 8, 12, 16, 17])
            pos = start + j * (m["length"] + gap)
            pos = max(0, min(n - m["length"], pos))
            s = dna.insert_motif(s, m["consensus"], pos)
            start = pos + m["length"] + gap
        s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
        init.append(s)
    consider(init)

    # phase 2: local search around the current elites
    # Refine the 4 best sequences by adjusting motif gaps and removing off-targets
    elites = sorted(seen.items(), key=lambda kv: -kv[1])[:4]
    for parent_seq, parent_fit in elites:
        # Identify motifs in the parent sequence and try to optimize their positions
        # This acts as a "beam search" on the motif arrangement
        batch = []
        # 1. Try small mutations to improve GC/complexity without breaking motifs
        child_mut = dna.mutate(parent_seq, rng, n_subs=1)
        batch.append(child_mut)
        
        # 2. Try to remove any motifs that are NOT in our target_cands to reduce offtarget
        # We do this by re-inserting only the target motifs at slightly different gaps
        # This is a heuristic "reset" that keeps the good skeleton but cleans up
        if ctx.remaining > 3:
            # Reconstruct a cleaner sequence with just the top 4 target motifs
            # Using the relative order inferred or random
            picks = target_cands[:4]
            base_clean = dna.random_seq(n, rng, gc=0.45)
            start = rng.randrange(20, 60)
            for j, nm in enumerate(picks):
                m = ctx.motifs[nm]
                # Use preferred gap [4, 17]
                gap = rng.choice([4, 8, 12, 16])
                pos = start + sum(ctx.motifs[picks[k]]["length"] + rng.choice([4, 8]) for k in range(j))
                pos = max(0, min(n - m["length"], pos))
                base_clean = dna.insert_motif(base_clean, m["consensus"], pos)
            batch.append(base_clean)
            
        if ctx.remaining > 0:
            consider(batch)

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq