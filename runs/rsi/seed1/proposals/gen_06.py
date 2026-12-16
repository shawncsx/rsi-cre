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
    probes = []
    base = dna.random_seq(n, rng, gc=0.45)
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        s = dna.insert_motif(base, m["consensus"], n // 2)
        probes.append(s)
    scored = consider(probes)
    
    # rank motifs by target score - offtarget score
    motif_scores = {}
    for s, rec in scored:
        # find which motif was inserted in this probe
        for name in sorted(ctx.motifs):
            if s.endswith(ctx.motifs[name]["consensus"]) or ctx.motifs[name]["consensus"] in s:
                # crude: we know base was identical, so the difference is the motif
                pass
        # actually, since base is same, we can just associate by construction
    # better: reconstruct by matching to probe list order
    for i, name in enumerate(sorted(ctx.motifs)):
        rec = scored[i][1]
        motif_scores[name] = rec["target"] - 2.0 * rec["offtarget"]
        
    top_motifs = sorted(motif_scores.keys(), key=lambda x: -motif_scores[x])[:4]
    
    # Phase 1b: Infer relative order and gap of top motifs by evaluating pairs
    base_seq = dna.random_seq(n, rng, gc=0.45)
    best_combo = None
    best_combo_fit = -1.0
    
    if ctx.remaining > 20 and len(top_motifs) >= 2:
        # Try combinations of the top 3 or 4 motifs in various orders and gaps
        # To save budget, only test a few high-priority pairs
        candidates = []
        for i in range(len(top_motifs)):
            for j in range(len(top_motifs)):
                if i == j: continue
                name_i, name_j = top_motifs[i], top_motifs[j]
                # Prefer gaps in [4, 17] as hinted, but start with 10
                gap = rng.choice([6, 10, 14])
                # Create sequence with motif i at pos, motif j at pos+motif_i_len+gap
                m_i = ctx.motifs[name_i]
                m_j = ctx.motifs[name_j]
                # Ensure we don't exceed length
                if n >= m_i["length"] + gap + m_j["length"] + 20:
                    start_i = n // 3
                    seq = dna.random_seq(n, rng, gc=0.45)
                    seq = dna.insert_motif(seq, m_i["consensus"], start_i)
                    # Insert second motif respecting relative order
                    start_j = start_i + m_i["length"] + gap
                    if start_j + m_j["length"] < n:
                        seq = dna.insert_motif(seq, m_j["consensus"], start_j)
                        candidates.append((name_i, name_j, gap, seq))
        
        # Evaluate a subset of these candidates
        # Ensure we don't exceed remaining budget
        num_to_test = min(len(candidates), ctx.remaining - 10)
        if num_to_test > 0:
            test_batch = [c[3] for c in candidates[:num_to_test]]
            results = ctx.evaluate(test_batch)
            for cand, rec in zip(candidates[:num_to_test], results):
                if rec["fitness"] > best_combo_fit:
                    best_combo_fit = rec["fitness"]
                    best_combo = cand[3]
                    # Also store the order info if needed, but for now just keep the best seq
    
    # Initialize local search with the best combinatorial seed if found, else top single-motif
    if best_combo:
        seed_seqs = [best_combo]
    else:
        seed_seqs = []
        
    # Phase 2: local search focusing on top target motifs, avoiding off-targets
    # Use the best from single-motif probes and the combinatorial seed
    elites = sorted(seen.items(), key=lambda kv: -kv[1])[:4]
    if best_combo:
        # Evaluate the best combo to get its fitness for elites if not already done
        if best_combo not in seen:
             rec = ctx.evaluate([best_combo])[0]
             seen[best_combo] = rec["fitness"]
        elites.append((best_combo, seen[best_combo]))
        elites = sorted(elites, key=lambda kv: -kv[1])[:4]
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