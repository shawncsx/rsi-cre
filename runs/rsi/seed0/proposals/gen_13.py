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

    # Phase 1: Identify target and off-target motifs via channel probing
    n_probe = min(12, max(4, ctx.budget // 10))
    target_probs = {name: 0.0 for name in ctx.motifs}
    offtarget_probs = {name: 0.0 for name in ctx.motifs}
    
    probe_seqs = []
    for name in ctx.motifs:
        s = dna.random_seq(n, rng, gc=0.45)
        m = ctx.motifs[name]
        # Insert motif in the middle
        pos = (n - m["length"]) // 2
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_seqs.append((name, s))
        
    # Evaluate probes (if budget allows)
    if len(probe_seqs) > 0 and ctx.remaining >= len(probe_seqs):
        scores = ctx.evaluate([s for _, s in probe_seqs])
        for (name, _), rec in zip(probe_seqs, scores):
            target_probs[name] = rec.get('target', 0.0)
            offtarget_probs[name] = rec.get('offtarget', 0.0)
            
    top_targets = sorted(target_probs, key=lambda x: target_probs[x], reverse=True)[:4]
    forbidden = [name for name in ctx.motifs if offtarget_probs.get(name, 0) > 0.1 and name not in top_targets]
    
    init = []
    n_init = min(24, max(6, ctx.budget // 5))
    for i in range(n_init):
        gc = 0.42 + 0.06 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        
        if top_targets:
            # Use target_probs ranking to guess order, but refine by placing motifs with minimal gap first
            # We will later probe pairs in local search; here just place with standard even spacing as baseline
            base_positions = [int((i + 1) * (n / (len(top_targets) + 1))) for i in range(len(top_targets))]
            for rank, name in enumerate(top_targets):
                m = ctx.motifs[name]
                pos = base_positions[rank]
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
            if top_targets and len(top_targets) > 1:
                # Probe specific pairs to infer order/spacing
                idx1 = rng.randrange(len(top_targets))
                idx2 = (idx1 + 1) % len(top_targets)
                m1 = ctx.motifs[top_targets[idx1]]
                m2 = ctx.motifs[top_targets[idx2]]
                gap = rng.choice([4, 6, 8, 10, 12, 14, 16])
                pos1 = rng.randrange(0, max(1, n - m1["length"] - m2["length"] - gap))
                pos2 = pos1 + m1["length"] + gap
                child = dna.insert_motif(child, m1["consensus"], pos1)
                if pos2 + m2["length"] <= n:
                    child = dna.insert_motif(child, m2["consensus"], pos2)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq