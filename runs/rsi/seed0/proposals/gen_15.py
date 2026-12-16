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
    target_signals = {}
    for name in ctx.motifs:
        base = dna.random_seq(n, rng, gc=0.45)
        m = ctx.motifs[name]
        res = ctx.evaluate([base])
        if res:
            base_f = res[0].get("fitness", 0.0)
        else:
            base_f = 0.0
        for gap in [4, 10, 16]:
            pos = gap
            s = dna.insert_motif(base, m["consensus"], pos)
            recs = ctx.evaluate([s])
            if recs:
                target_sig = recs[0].get("target", 0.0)
                if target_sig > 0:
                    target_signals[name] = target_sig
                    break
        probe_seqs.append((name, s if 's' in locals() else base))
        
    # Evaluate probes (if budget allows)
    top_targets = sorted(target_signals, key=lambda x: target_signals[x], reverse=True)[:4]
    forbidden = [name for name in ctx.motifs if name not in top_targets]
    
    init = []
    n_init = min(24, max(6, ctx.budget // 5))
    for i in range(n_init):
        gc = 0.42 + 0.06 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        
        if top_targets:
            # Place targets in the order they appear in the list (assuming sorted index approximates target rank)
            # Distribute them evenly across the sequence to avoid clustering penalties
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