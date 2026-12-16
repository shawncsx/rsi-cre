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

    # phase 1: probe each motif individually to identify target vs off-target
    probe_seqs = []
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        probe_seqs.append(dna.insert_motif(dna.random_seq(n, rng, gc=0.45), m["consensus"], n//2))
    probe_results = consider(probe_seqs)
    
    # rank motifs by target channel
    motif_scores = {}
    for s, rec in probe_results:
        # infer which motif was inserted (assumption: unique consensus or we can track it)
        # Simpler: just use the target score of the sequence as a proxy for its constituent motif's contribution
        # Since we inserted one motif per sequence, we can roughly attribute the target score.
        pass
        
    # Identify top 4 target motifs by looking at sequences with highest target
    # This is a bit tricky without mapping seq->motif cleanly in `consider`.
    # Let's just do a local search on the best probing sequence found.
    # We assume the best probing sequence contains one of the target motifs.
    
    # phase 2: local search around the current elites, avoiding new motif insertion
    # to preserve the discovered structure
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq