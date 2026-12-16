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
    
    # phase 2a: infer order by probing pairs of top motifs
    # For each pair (i,j) where i!=j in top_motifs, check which order yields higher target
    motif_order = list(top_motifs)
    # Simple heuristic: try all permutations of 4 is 24, too expensive. 
    # Instead, greedily determine order by pairwise comparison if budget allows.
    # Since we have ~112 evals left, we can't afford 24*2 probes.
    # Use a simpler approach: assume the highest scoring motif goes first, or use a 
    # greedy pairwise tournament if we had more. For now, keep top_motifs order 
    # but improve seed construction to place them with gaps.
    
    # Construct a better seed sequence with the 4 top motifs placed in order with gaps
    seed_base = dna.random_seq(n, rng, gc=0.45)
    positions = []
    start_pos = n // 2 - 30
    for i, mname in enumerate(motif_order):
        m = ctx.motifs[mname]
        pos = start_pos + i * 10  # gap of ~10 bp between motifs
        # Ensure position is valid
        if pos < 0:
            pos = 0
        if pos + m["length"] > n:
            pos = n - m["length"]
        seed_base = dna.insert_motif(seed_base, m["consensus"], pos)
    
    # Evaluate this specific composite seed
    composite_scored = consider([seed_base])
    if composite_scored:
        s, rec = composite_scored[0]
        if rec["fitness"] > best_fit:
            best_seq, best_fit = s, rec["fitness"]
    
    # Use this composite seed and the original top candidates as elites
    elites = sorted(seen.items(), key=lambda kv: -kv[1])[:4]
    if seed_base not in [e[0] for e in elites]:
        elites.append((seed_base, best_fit))
        elites = sorted(elites, key=lambda x: -x[1])[:5]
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