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

    # phase 1: efficiently probe top candidates to infer target motifs
    motif_names = sorted(ctx.motifs.keys())
    
    # Probe top 6 motifs to save budget for candidate assembly
    probe_candidates = [nm for nm in motif_names if rng.random() < 0.5][:6]
    if not probe_candidates:
        probe_candidates = motif_names[:4]
        
    probe_seqs = []
    probe_map = {}
    for name in probe_candidates:
        m = ctx.motifs[name]
        bg = dna.random_seq(n, rng, gc=0.45)
        pos = (n - m["length"]) // 2
        seq = dna.insert_motif(bg, m["consensus"], pos)
        probe_seqs.append(seq)
        probe_map[seq] = name
        
    probe_results = []
    if ctx.remaining > 0:
        probe_results = consider(probe_seqs)
        
    motif_target_scores = {m: 0.0 for m in motif_names}
    for s, rec in probe_results:
        name = probe_map.get(s)
        if name:
            motif_target_scores[name] = max(motif_target_scores[name], rec.get("target", 0.0))
            
    # Rank all motifs; top 4 are our target candidates
    ranked_motifs = sorted(motif_names, key=lambda m: (-motif_target_scores[m], m))
    target_motifs = ranked_motifs[:4]

    # Skip pairwise probing to save budget
    init = []
    n_init = min(12, max(6, ctx.budget // 8))
    ordered = target_motifs
    for i in range(n_init):
        gc = 0.42 + 0.06 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        # Place all 4 motifs in sequence with optimized gaps
        if ordered:
            pos_cursor = 20 + rng.randint(0, 20)
            gap_options = [4, 8, 12, 16]
            for name in ordered:
                m = ctx.motifs[name]
                if pos_cursor + m["length"] >= n:
                    break
                pos = pos_cursor
                s = dna.insert_motif(s, m["consensus"], pos)
                gap = rng.choice(gap_options)
                pos_cursor = pos + m["length"] + gap
        init.append(s)
    if ctx.remaining > 0:
        consider(init)

    # phase 2: local search around the current elites
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 8)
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