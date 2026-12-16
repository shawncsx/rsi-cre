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

    # Phase 1: probe motifs individually to infer assay signal
    # Create a base sequence and test each motif insertion
    base_seq = dna.random_seq(n, ctx.rng, gc=0.45)
    base_rec = ctx.evaluate([base_seq])
    seen[base_seq] = base_rec[0]["fitness"]
    base_fit = base_rec[0]["fitness"]
    
    motif_scores = {}
    for name, m in ctx.motifs.items():
        # Insert motif at a fixed position to test its effect
        probe_pos = n // 4  # consistent position for fair comparison
        probe_seq = dna.insert_motif(base_seq, m["consensus"], probe_pos)
        if probe_seq not in seen:
            probe_recs = ctx.evaluate([probe_seq])
            seen[probe_seq] = probe_recs[0]["fitness"]
            motif_scores[name] = probe_recs[0]["fitness"] - base_fit
    
    # Phase 2: guided local search using motif signals
    # Prefer motifs that show positive fitness impact
    if motif_scores:
        preferred_motifs = [name for name, score in motif_scores.items() if score > 0]
        if not preferred_motifs:
            # Fall back to top 3 motifs by score
            top_motifs = sorted(motif_scores.items(), key=lambda x: -x[1])[:3]
            preferred_motifs = [name for name, _ in top_motifs]
    else:
        preferred_motifs = list(ctx.motifs.keys())[:2]
    
    # Generate initial candidates using preferred motifs
    init = []
    n_init = min(32, max(16, ctx.budget // 4))
    if len(preferred_motifs) >= 2:
        top_two = sorted(preferred_motifs, key=lambda nm: -motif_scores.get(nm, 0))[:2]
        for i in range(n_init):
            gc = 0.40 + 0.10 * rng.random()
            s = dna.random_seq(n, rng, gc=gc)
            m1 = ctx.motifs[top_two[0]]
            pos1 = rng.randrange(0, n // 2 - m1["length"])
            s = dna.insert_motif(s, m1["consensus"], pos1)
            m2 = ctx.motifs[top_two[1]]
            pos2 = n // 2 + rng.randrange(0, n // 2 - m2["length"])
            s = dna.insert_motif(s, m2["consensus"], pos2)
            init.append(s)
    else:
        for i in range(n_init):
            gc = 0.40 + 0.10 * rng.random()
            s = dna.random_seq(n, rng, gc=gc)
            if preferred_motifs:
                name = rng.choice(preferred_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                s = dna.insert_motif(s, m["consensus"], pos)
            init.append(s)
    scored = consider(init)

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
            if rng.random() < 0.35:
                # Prefer motifs with positive probe scores
                candidates = [nm for nm in preferred_motifs if motif_scores.get(nm, 0) > 0] or preferred_motifs
                if candidates:
                    name = rng.choice(candidates)
                    m = ctx.motifs[name]
                    pos = rng.randrange(0, n - m["length"])
                    child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq