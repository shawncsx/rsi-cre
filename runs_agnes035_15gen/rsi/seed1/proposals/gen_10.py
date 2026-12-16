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

    # phase 1: probe individual motifs on a clean background to infer rewards
    n_probe = min(len(ctx.motifs), ctx.budget // 4)
    probe_seqs = []
    probe_records = {}
    base_gc = 0.50
    clean_base = dna.random_seq(n, rng, gc=base_gc)
    probe_names = sorted(ctx.motifs.keys())
    for name in probe_names[:n_probe]:
        m = ctx.motifs[name]
        s = dna.insert_motif(clean_base, m["consensus"], n // 2)
        s = dna.repair_gc(s, base_gc, rng, tolerance=0.03)
        probe_seqs.append(s)
    
    probe_out = consider(probe_seqs)
    # Build metrics: target and off-target
    target_scores = {}
    offtarget_scores = {}
    for name, seq in zip(probe_names[:n_probe], probe_seqs):
        if seq in probe_out:
            rec = dict(probe_out[probe_out.index((seq, None))[1]] if False else next(r for s, r in probe_out if s == seq))
            target_scores[name] = rec.get("target", 0.0)
            offtarget_scores[name] = rec.get("offtarget", 0.0)
            
    # Select top motifs: high target, low offtarget
    valid_motifs = [name for name in probe_names[:n_probe] if name in target_scores]
    top_motifs = sorted(valid_motifs, key=lambda k: (target_scores[k] - 2.0*offtarget_scores[k]), reverse=True)[:5]
    if not top_motifs:
        top_motifs = valid_motifs[:2]
        
    # Build weighted motif selection: prioritize top-ranked motifs
    motif_weights = {}
    for i, name in enumerate(top_motifs):
        motif_weights[name] = len(top_motifs) - i
    total_weight = sum(motif_weights.values())
    
    def pick_motif_weighted():
        r = rng.random() * total_weight
        cum = 0
        for name, w in motif_weights.items():
            cum += w
            if r < cum:
                return name
        return top_motifs[0]

    # phase 2: local search with targeted motif insertion
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 12)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=1)
            # Insert top motifs to satisfy target, avoid offtarget-heavy motifs
            if top_motifs and rng.random() < 0.7:
                name = pick_motif_weighted()
                m = ctx.motifs[name]
                pos = rng.randrange(n // 4, 3 * n // 4 - m["length"] + 1)
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, base_gc, rng, tolerance=0.02)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq