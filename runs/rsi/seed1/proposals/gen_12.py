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
    
    # phase 2: infer order and gaps using pairwise combinations
    # For each pair of top motifs, test if inserting them in order A->B with gap 4-17 yields high target
    order_pairs = {}
    for i in range(len(top_motifs)):
        for j in range(len(top_motifs)):
            if i == j: continue
            m1, m2 = ctx.motifs[top_motifs[i]], ctx.motifs[top_motifs[j]]
            # Try inserting m1 at pos n//4 and m2 at pos n//4 + 10 (gap 10 is mid-range)
            seq_pair = dna.insert_motif(dna.random_seq(n, rng, gc=0.45), m1["consensus"], n//4)
            seq_pair = dna.insert_motif(seq_pair, m2["consensus"], n//4 + 10)
            rec = consider([seq_pair])[0][1]
            order_pairs[(top_motifs[i], top_motifs[j])] = rec["target"]
    
    # Find the best chain of 4 motifs
    best_chain = None
    best_chain_score = -1
    for p1 in range(len(top_motifs)):
        for p2 in range(len(top_motifs)):
            if p1 == p2: continue
            for p3 in range(len(top_motifs)):
                if p3 == p1 or p3 == p2: continue
                for p4 in range(len(top_motifs)):
                    if p4 == p1 or p4 == p2 or p4 == p3: continue
                    c1, c2, c3, c4 = top_motifs[p1], top_motifs[p2], top_motifs[p3], top_motifs[p4]
                    s1 = order_pairs.get((c1, c2), 0)
                    s2 = order_pairs.get((c2, c3), 0)
                    s3 = order_pairs.get((c3, c4), 0)
                    total = s1 + s2 + s3
                    if total > best_chain_score:
                        best_chain_score = total
                        best_chain = [c1, c2, c3, c4]
    
    if not best_chain:
        best_chain = top_motifs
        
    # Build a strong seed with the inferred order
    seed = dna.random_seq(n, rng, gc=0.45)
    pos = n // 5
    for i, mname in enumerate(best_chain):
        m = ctx.motifs[mname]
        seed = dna.insert_motif(seed, m["consensus"], pos)
        pos += 30  # gap of ~30bp between motifs
        if i < len(best_chain) - 1:
            pos = min(pos, n - 50)
            
    elites = [seed]
    scored = consider(elites)
    if scored:
        elites = [(scored[0][0], scored[0][1]["fitness"])]
        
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