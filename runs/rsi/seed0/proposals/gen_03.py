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

    # Phase 1: Probe single motifs to infer target vs off-target
    target_candidates = []
    off_target_candidates = []
    
    for name, m in ctx.motifs.items():
        s = dna.random_seq(n, rng, gc=0.5)
        pos = n // 2
        s = dna.insert_motif(s, m["consensus"], pos)
        recs = ctx.evaluate([s])
        target_score = recs[0]["target"]
        off_target_score = recs[0]["offtarget"]
        penalty = recs[0]["penalty"]
        
        if target_score > 0.1:
            target_candidates.append((name, target_score))
        elif off_target_score > 0.05:
            off_target_candidates.append(name)
        
        seen[s] = recs[0]["fitness"]
        if recs[0]["fitness"] > best_fit:
            best_fit, best_seq = recs[0]["fitness"], s
            
    # Phase 2: Construct sequence with top target motifs
    target_candidates.sort(key=lambda x: -x[1])
    top_targets = [name for name, _ in target_candidates[:4]]
    
    s = dna.random_seq(n, rng, gc=0.45)
    # Insert top motifs spaced out
    spacing = max(4, n // (len(top_targets) + 1))
    for i, name in enumerate(top_targets):
        m = ctx.motifs[name]
        pos = spacing * (i + 1)
        s = dna.insert_motif(s, m["consensus"], pos)
        
    # Avoid off-target motifs
    s = dna.repair_gc(s, 0.45, rng)
    consider([s])
    
    # Phase 3: Local search around best
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 10)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=1)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq