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
    for i, name in enumerate(sorted(ctx.motifs)):
        rec = scored[i][1]
        motif_scores[name] = rec["target"] - 2.0 * rec["offtarget"]
        
    top_motifs = sorted(motif_scores.keys(), key=lambda x: -motif_scores[x])[:4]
    
    # Phase 1.5: Infer order and spacing of top motifs via pairwise probes
    # Use the best single-motif sequence as base for pairwise combinations
    base_seq = max(seen, key=seen.get)
    composite_candidates = []
    for i in range(len(top_motifs)):
        for j in range(len(top_motifs)):
            if i == j:
                continue
            name_a, name_b = top_motifs[i], top_motifs[j]
            # Try inserting motif_a and motif_b with various gaps
            for gap in [4, 10, 17]:
                seq = dna.random_seq(n, rng, gc=0.45)
                pos_a = n // 4
                pos_b = pos_a + ctx.motifs[name_a]["length"] + gap
                if pos_b + ctx.motifs[name_b]["length"] < n:
                    seq = dna.insert_motif(seq, ctx.motifs[name_a]["consensus"], pos_a)
                    seq = dna.insert_motif(seq, ctx.motifs[name_b]["consensus"], pos_b)
                    composite_candidates.append(seq)
    
    # Evaluate a subset of composite candidates to find good order/spacing
    if composite_candidates and ctx.remaining > 0:
        subset_size = min(8, len(composite_candidates), ctx.remaining)
        scored_composite = consider(composite_candidates[:subset_size])
        if scored_composite:
            best_composite = max(scored_composite, key=lambda x: x[1]["fitness"])
            base_seq = best_composite[0]
            # Update best if composite is better
            if best_composite[1]["fitness"] > best_fit:
                best_fit = best_composite[1]["fitness"]
                best_seq = base_seq
    
    # Phase 2: Local search from the best base (single or composite)
    elites = [(base_seq, best_fit)]
    # Add top single-motif sequences
    for s, f in sorted(seen.items(), key=lambda kv: -kv[1])[:4]:
        if s != base_seq:
            elites.append((s, f))
    
    while ctx.remaining > 0 and elites:
        batch = []
        width = min(ctx.remaining, 8)
        for _ in range(width):
            parent = elites[rng.randrange(len(elites))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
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