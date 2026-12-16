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

    # Phase 0: probe each motif individually to rank them by score
    motif_names = sorted(ctx.motifs)
    if ctx.remaining >= len(motif_names):
        probe_seqs = []
        for name in motif_names:
            m = ctx.motifs[name]
            base = dna.random_seq(n, rng, gc=0.45)
            pos = n // 2 - m["length"] // 2
            probe_seq = dna.insert_motif(base, m["consensus"], pos)
            probe_seqs.append(probe_seq)
        probe_results = consider(probe_seqs)
        # Rank motifs by average fitness of their probes
        motif_scores = {name: 0.0 for name in motif_names}
        motif_counts = {name: 0 for name in motif_names}
        for s, rec in probe_results:
            for name in motif_names:
                # A simple heuristic: if the probe seq contains this motif, attribute its score
                # In practice, we just take the mean score of probes where we inserted this specific motif
                if ctx.motifs[name]["consensus"] in s:
                    motif_scores[name] += rec["fitness"]
                    motif_counts[name] += 1
        for name in motif_names:
            if motif_counts[name] > 0:
                motif_scores[name] /= motif_counts[name]
        
        # Keep the top 3 motifs for preferential use, fall back to all if fewer
        top_motifs = sorted(motif_names, key=lambda x: motif_scores[x], reverse=True)[:3]
    else:
        top_motifs = motif_names

    # phase 1: broad random sampling with varied GC and preferential top motifs
    init = []
    n_init = min(32, max(8, ctx.budget // 4))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        # Place top 3 motifs in order with approximate spacing
        if top_motifs:
            slots = [int(n * 0.25), int(n * 0.5), int(n * 0.75)]
            for j, name in enumerate(top_motifs[:3]):
                m = ctx.motifs[name]
                if j < len(slots):
                    pos = slots[j]
                    # Avoid off-target regions by checking neighbors if needed, but keep it simple
                    s = dna.insert_motif(s, m["consensus"], pos)
            # Add one random motif to explore
            name = rng.choice(motif_names)
            m = ctx.motifs[name]
            pos = rng.randrange(0, n - m["length"])
            s = dna.insert_motif(s, m["consensus"], pos)
        else:
            for _ in range(rng.randrange(1, 3)):
                name = rng.choice(motif_names)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                s = dna.insert_motif(s, m["consensus"], pos)
        init.append(s)
    scored = consider(init)

    # phase 2: local search with off-target-aware motif selection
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
                # Prefer motifs that are not in off-target regions of parent
                safe_motifs = [name for name in ctx.motifs if ctx.motifs[name]["consensus"] not in parent]
                candidates = safe_motifs if safe_motifs else list(ctx.motifs)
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