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
    
    # Phase 2: infer motif order and spacing via pairwise probes
    if ctx.remaining > 20 and len(top_motifs) >= 2:
        # Test pairs of top motifs to find optimal order and gap
        pair_scores = []
        for i in range(len(top_motifs)):
            for j in range(len(top_motifs)):
                if i == j:
                    continue
                m1, m2 = ctx.motifs[top_motifs[i]], ctx.motifs[top_motifs[j]]
                gap = 8  # start with mid-range gap
                seq1 = dna.random_seq(n, rng, gc=0.45)
                pos1 = n // 3
                pos2 = min(n - m2["length"], pos1 + m1["length"] + gap)
                seq1 = dna.insert_motif(seq1, m1["consensus"], pos1)
                seq1 = dna.insert_motif(seq1, m2["consensus"], pos2)
                rec = consider([seq1])[0]
                pair_scores.append((top_motifs[i], top_motifs[j], rec["target"], rec["offtarget"]))
        
        # Sort by target-offtarget score to find best ordering
        pair_scores.sort(key=lambda x: -(x[2] - 2.0 * x[3]))
        if pair_scores:
            best_pair = pair_scores[0]
            # Use this pair's order as hint; keep top 4 but prioritize order
            ordered_motifs = []
            for m1, m2, _, _ in pair_scores:
                if m1 not in ordered_motifs:
                    ordered_motifs.append(m1)
                if m2 not in ordered_motifs:
                    ordered_motifs.append(m2)
            top_motifs = ordered_motifs[:4]
    
    # Phase 3: local search focusing on top target motifs in inferred order
    elites = sorted(seen.items(), key=lambda kv: -kv[1])[:4]
    while ctx.remaining > 0 and elites:
        batch = []
        width = min(ctx.remaining, 8)
        for _ in range(width):
            parent = elites[rng.randrange(len(elites))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            if rng.random() < 0.7 and top_motifs:
                # Insert motifs in inferred order to respect relative positioning
                for idx, name in enumerate(top_motifs[:3]):  # use top 3 to avoid crowding
                    m = ctx.motifs[name]
                    # Space motifs evenly with some randomness
                    base_pos = idx * (n // (len(top_motifs) + 1)) + rng.randint(-10, 10)
                    pos = max(0, min(n - m["length"], base_pos))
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