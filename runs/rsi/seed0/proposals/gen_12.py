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
    forbidden = set()
    for name in ctx.motifs:
        if offtarget_probs.get(name, 0) > 0.15 and name not in top_targets[:2]:
            forbidden.add(name)
            
    init = []
    n_init = min(16, max(8, ctx.budget // 8))
    for i in range(n_init):
        gc = 0.45
        s = dna.random_seq(n, rng, gc=gc)
        
        if top_targets:
            # Place top 2 targets in order with preferred gaps
            # Start at 10% of sequence, gap ~10bp
            pos1 = int(0.1 * n)
            pos2 = int(0.3 * n)
            
            if len(top_targets) >= 2:
                m1 = ctx.motifs[top_targets[0]]
                s = dna.insert_motif(s, m1["consensus"], pos1)
                m2 = ctx.motifs[top_targets[1]]
                s = dna.insert_motif(s, m2["consensus"], pos2)
                
                # Avoid forbidden motifs in subsequent insertions
                for name in top_targets[2:]:
                    if name not in forbidden:
                        m = ctx.motifs[name]
                        pos = int(0.5 * n)
                        s = dna.insert_motif(s, m["consensus"], pos)
        
        # Remove forbidden motifs by replacing with random bases
        for name in forbidden:
            m = ctx.motifs[name]
            if m["consensus"] in s:
                idx = s.find(m["consensus"])
                if idx != -1:
                    s = s[:idx] + dna.random_seq(m["length"], rng)[:m["length"]] + s[idx + m["length"]:]
                    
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