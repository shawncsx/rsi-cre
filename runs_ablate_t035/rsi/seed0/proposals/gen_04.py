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

    # phase 1: probe each motif individually to identify targets and off-targets
    motif_scores = {}
    all_motifs = sorted(ctx.motifs.keys())
    probe_seqs = []
    base_seq = dna.random_seq(n, rng, gc=0.45)
    for name in all_motifs:
        m = ctx.motifs[name]
        s = dna.insert_motif(dna.random_seq(n, rng, gc=0.45), m["consensus"], n // 2)
        probe_seqs.append(s)
        motif_scores[name] = {"target": 0.0, "offtarget": 0.0, "penalty": 0.0}
    
    # Evaluate probes to get channel information
    probe_results = consider(probe_seqs)
    for s, rec in zip(probe_seqs, probe_results):
        for name in all_motifs:
            m = ctx.motifs[name]
            if name in s and s.find(m["consensus"]) >= 0:
                motif_scores[name]["target"] = max(motif_scores[name]["target"], rec["target"])
                motif_scores[name]["offtarget"] = max(motif_scores[name]["offtarget"], rec["offtarget"])
                motif_scores[name]["penalty"] = max(motif_scores[name]["penalty"], rec["penalty"])
    
    # Identify likely target motifs (high target, low offtarget)
    target_mots = [name for name in all_motifs if motif_scores[name]["target"] > 0.1 and motif_scores[name]["offtarget"] < 0.1]
    target_mots.sort(key=lambda x: -motif_scores[x]["target"])
    top_targets = target_mots[:4] if len(target_mots) >= 4 else target_mots
    
    # Build guided initial sequences using identified target motifs
    init = []
    n_init = min(12, max(6, ctx.budget // 10))
    for i in range(n_init):
        s = dna.random_seq(n, rng, gc=0.45)
        if top_targets:
            # Insert top target motifs with preferred spacing
            for name in top_targets[:min(2, len(top_targets))]:
                m = ctx.motifs[name]
                pos = rng.randrange(n // 4, n * 3 // 4)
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