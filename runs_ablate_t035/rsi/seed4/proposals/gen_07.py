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

    # phase 1: probe each motif to infer target vs off-target
    motif_names = sorted(ctx.motifs)
    n_probe = min(len(motif_names), ctx.budget // 2)
    probe_seqs = []
    for name in motif_names[:n_probe]:
        m = ctx.motifs[name]
        base = dna.random_seq(n, rng, gc=0.45)
        pos = rng.randrange(0, n - m["length"])
        s = dna.insert_motif(base, m["consensus"], pos)
        probe_seqs.append((name, s))
    scored = []
    for name, s in probe_seqs:
        res = consider([s])
        if res:
            scored.append((name, res[0][1]))
    
    # rank motifs by net benefit (target - offtarget) to identify true targets
    motif_scores = {}
    for name, rec in scored:
        t = rec.get("target", 0.0)
        o = rec.get("offtarget", 0.0)
        p = rec.get("penalty", 0.0)
        # We want to maximize target and minimize offtarget
        # A motif is likely a "target" if it adds to the target channel without adding to offtarget
        net_score = t - 2.0 * o - 0.5 * p
        motif_scores[name] = (net_score, t, o, p)
    
    # Sort by net score
    ranked = sorted(motif_scores.items(), key=lambda kv: -kv[1][0])
    
    # Select the top 4 with positive net contribution
    top_motifs = []
    for name, sc in ranked:
        if len(top_motifs) == 4:
            break
        # Only include if it actually contributes to target more than it hurts
        if sc[1] > 0 and sc[1] > sc[2]: 
            top_motifs.append(name)
    
    # Fallback: if we didn't find 4 good ones, just take the top 4 by net score
    if len(top_motifs) < 4:
        for name, sc in ranked:
            if len(top_motifs) >= 4:
                break
            if name not in top_motifs:
                top_motifs.append(name)
    
    # Infer correct motif order via targeted pair-probing
    if len(top_motifs) >= 2:
        best_order = []
        remaining_mots = list(top_motifs)
        for _ in range(len(top_motifs)):
            if not remaining_mots: break
            best_m, best_pair_fit = None, -1.0
            for m1 in remaining_mots:
                # Try placing m1 immediately after the current best sequence, or at start
                if not best_order:
                    s_probe = dna.random_seq(n, rng, gc=0.45)
                    pos1 = rng.randrange(0, 20)
                    s_probe = dna.insert_motif(s_probe, ctx.motifs[m1]["consensus"], pos1)
                else:
                    s_probe = dna.random_seq(n, rng, gc=0.45)
                    # Place best_order sequentially, then m1 with a gap
                    start = rng.randrange(0, 10)
                    cur_pos = start
                    for m_cur in best_order:
                        m_cur_len = ctx.motifs[m_cur]["length"]
                        s_probe = dna.insert_motif(s_probe, ctx.motifs[m_cur]["consensus"], cur_pos)
                        cur_pos += m_cur_len + 8 # default 8bp gap
                    gap = rng.choice([4, 6, 8, 10, 12, 14, 16])
                    pos_m1 = cur_pos + gap
                    if pos_m1 + ctx.motifs[m1]["length"] <= n:
                        s_probe = dna.insert_motif(s_probe, ctx.motifs[m1]["consensus"], pos_m1)
                
                res = consider([s_probe])
                if res and res[0][1]["fitness"] > best_pair_fit:
                    best_pair_fit = res[0][1]["fitness"]
                    best_m = m1
            
            if best_m:
                best_order.append(best_m)
                remaining_mots.remove(best_m)
        
        # Rebuild structured candidate using the inferred order
        top_motifs = best_order

    # build a structured candidate with inferred order
    base = dna.random_seq(n, rng, gc=0.45)
    structured = base
    cur_pos = rng.randrange(0, 10)
    for name in top_motifs:
        m = ctx.motifs[name]
        gap = rng.choice([4, 6, 8, 10, 12, 14, 16])
        pos = cur_pos + gap
        if pos + m["length"] <= n:
            structured = dna.insert_motif(structured, m["consensus"], pos)
            cur_pos = pos + m["length"]
    structured = dna.repair_gc(structured, 0.45, rng, tolerance=0.03)
    consider([structured])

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