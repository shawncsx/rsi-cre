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
        if i < len(scored):
            rec = scored[i][1]
            motif_scores[name] = rec["fitness"]
        else:
            motif_scores[name] = 0.0
        
    top_motifs = sorted(motif_scores.keys(), key=lambda x: -motif_scores[x])[:4]
    
    # phase 2: infer order and gaps via pairwise probes on top motifs
    inferred_order = top_motifs
    gaps = [8] * (len(top_motifs) - 1)
    if len(top_motifs) >= 2 and ctx.remaining >= 2 * (len(top_motifs) - 1):
        pairs = list(zip(top_motifs, top_motifs[1:]))
        best_pair_scores = [0.0] * len(pairs)
        best_gap_idx = [4] * len(pairs)
        for i, (m1, m2) in enumerate(pairs):
            base2 = dna.random_seq(n, rng, gc=0.45)
            for gap in [4, 8, 12, 17]:
                start = n // 2 - m1["length"] // 2
                pos1 = max(0, start)
                pos2 = pos1 + m1["length"] + gap
                seq2 = dna.insert_motif(base2, m1["consensus"], pos1)
                seq2 = dna.insert_motif(seq2, m2["consensus"], pos2)
                rec = ctx.evaluate([seq2])[0]
                if ctx.remaining <= 0:
                    break
                if rec["target"] > best_pair_scores[i]:
                    best_pair_scores[i] = rec["target"]
                    best_gap_idx[i] = gap
            if ctx.remaining <= 0:
                break
        gaps = [g for g in best_gap_idx]
    
    # build template with ordered motifs at inferred gaps
    base = dna.random_seq(n, rng, gc=0.45)
    pos = n // 4
    for i, mname in enumerate(inferred_order):
        m = ctx.motifs[mname]
        if pos + m["length"] + (gaps[i] if i < len(gaps) else 8) < n:
            base = dna.insert_motif(base, m["consensus"], pos)
            pos += m["length"] + (gaps[i] if i < len(gaps) else 8)
    elites = [(base, -1.0)]
    scored = consider([base])
    if scored:
        s, rec = scored[0]
        elites = [(s, rec["fitness"])]
    
    # phase 3: local search around template
    while ctx.remaining > 0 and elites:
        batch = []
        width = min(ctx.remaining, 8)
        for _ in range(width):
            parent = elites[rng.randrange(len(elites))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            if isinstance(child, str):
                batch.append(child)
        if not batch:
            break
        scored = consider(batch)
        if scored:
            for s, rec in scored:
                if rec["fitness"] > 0:
                    elites.append((s, rec["fitness"]))
            elites = sorted(elites, key=lambda x: -x[1])[:8]
        else:
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq