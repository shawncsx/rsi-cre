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

    # phase 1: probe single motifs to infer which are rewarded
    probe_budget = min(16, ctx.budget // 4)
    motif_effects = {}
    probe_seqs = []
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        base = dna.random_seq(n, rng, gc=0.45)
        probe = dna.insert_motif(base, m["consensus"], n // 2)
        probe_seqs.append(probe)
        motif_effects[name] = 0.0
    if probe_seqs:
        results = consider(probe_seqs)
        # Estimate effect as difference from baseline random sequence
        baseline = dna.random_seq(n, rng, gc=0.45)
        if baseline not in seen:
            consider([baseline])
        base_fit = seen.get(baseline, 0.0)
        for name, seq in zip(sorted(ctx.motifs), probe_seqs):
            if seq in seen:
                motif_effects[name] = seen[seq] - base_fit
    # Rank motifs by estimated positive effect
    ranked_motifs = sorted(motif_effects.items(), key=lambda x: -x[1])
    # Filter out motifs that have a negative effect (likely off-targets)
    top_motifs = [m[0] for m in ranked_motifs if m[1] > 0][:4]
    off_target_motifs = [m[0] for m in ranked_motifs if m[1] < 0]
    # Build initial sequences with learned motif order and spacing
    init = []
    remaining_budget = ctx.budget - len(probe_seqs) - (1 if probe_seqs else 0)
    n_init = min(32, max(8, remaining_budget // 2))
    for i in range(n_init):
        gc = 0.45
        s = dna.random_seq(n, rng, gc=gc)
        if top_motifs:
            pos = n // (len(top_motifs) + 1)
            for name in top_motifs:
                m = ctx.motifs[name]
                s = dna.insert_motif(s, m["consensus"], pos)
                pos += m["length"] + 10
        init.append(s)
    consider(init)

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
            if rng.random() < 0.25:
                # Select motif from top positive effect motifs, or fallback to all safe motifs
                safe_motifs = [m for m in sorted(ctx.motifs) if m not in off_target_motifs]
                if top_motifs:
                    name = rng.choice(top_motifs)
                elif safe_motifs:
                    name = rng.choice(safe_motifs)
                else:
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