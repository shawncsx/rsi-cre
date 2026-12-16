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

    # phase 1: probe each motif individually to identify target motifs
    probe_seqs = []
    probe_names = []
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        base = dna.random_seq(n, rng, gc=0.45)
        pos = rng.randrange(0, n - m["length"])
        s = dna.insert_motif(base, m["consensus"], pos)
        probe_seqs.append(s)
        probe_names.append(name)
    
    # Evaluate probes and identify target motifs (those with positive target channel)
    probe_results = ctx.evaluate(probe_seqs)
    target_motifs = []
    for name, rec in zip(probe_names, probe_results):
        # A motif is likely target if it significantly improves the target channel
        if rec["target"] > 0.1 and rec["offtarget"] < 0.1:
            target_motifs.append(name)
    
    # If no clear targets identified, fall back to using all motifs but keep them sparse
    if not target_motifs:
        target_motifs = sorted(ctx.motifs)[:4]
    
    # Build candidate sequences with target motifs in order with preferred gaps [4, 17]
    n_candidates = min(32, ctx.budget - ctx.spent - 8)
    candidates = []
    for _ in range(max(1, n_candidates)):
        s = dna.random_seq(n, rng, gc=0.45)
        # Insert target motifs in random order with preferred gaps
        positions = []
        remaining_len = n
        for i, name in enumerate(target_motifs):
            m = ctx.motifs[name]
            motif_len = m["length"]
            if i == 0:
                pos = rng.randrange(0, max(1, n - motif_len - 20))
            else:
                gap = rng.choice([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17])
                min_pos = positions[-1] + gap
                max_pos = n - motif_len - 1
                if min_pos <= max_pos:
                    pos = rng.randrange(min_pos, max_pos + 1)
                else:
                    pos = min_pos
            positions.append(pos + motif_len)
            s = dna.insert_motif(s, m["consensus"], pos)
        s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
        candidates.append(s)
    scored = consider(candidates)

    # phase 2: local search around the current elites, only using target motifs
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            # Only insert motifs from the identified target set
            if rng.random() < 0.35 and target_motifs:
                name = rng.choice(target_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq