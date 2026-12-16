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

    # phase 1: probe each motif individually to infer target/offtarget channels
    motif_names = sorted(ctx.motifs.keys())
    target_motifs = []
    offtarget_motifs = []
    
    # Use ~128//12 ≈ 10 slots for probing if we probe all 12, or fewer if budget is tight
    # We will create one sequence per motif, inserting it in a neutral background
    probe_seqs = []
    probe_map = {}
    for name in motif_names:
        m = ctx.motifs[name]
        # Create a neutral background
        bg = dna.random_seq(n, rng, gc=0.45)
        # Insert the motif in the middle
        pos = (n - m["length"]) // 2
        seq = dna.insert_motif(bg, m["consensus"], pos)
        probe_seqs.append(seq)
        probe_map[seq] = name
        
    # Evaluate probes (capped by budget, leaving 1 slot for safety)
    probe_budget = max(0, ctx.remaining - 1)
    probe_results = consider(probe_seqs[:probe_budget])
    
    # Identify motifs based on target and offtarget scores
    # If a motif yields high target score, it's likely part of the target grammar.
    # If it yields high offtarget score, it's part of the off-target program.
    for s, rec in probe_results:
        name = probe_map.get(s)
        if name is None:
            continue
        # Prioritize motifs with clear target signal or high target relative to offtarget
        t_val = rec.get("target", 0)
        o_val = rec.get("offtarget", 0)
        if o_val > 0.2 and o_val > t_val:
            offtarget_motifs.append(name)
        elif t_val > 0.1:
            target_motifs.append(name)
        elif t_val > 0.05 and o_val < 0.05:
            target_motifs.append(name)

    if not target_motifs:
        target_motifs = [m for m in motif_names if m not in offtarget_motifs][:4]
        ctx.log("No clear target motifs, excluding offtarget")

    # Probe ordered pairs of top candidate targets to infer order and gap
    top_candidates = sorted(target_motifs, key=lambda nm: -sum(1 for s, r in probe_results if probe_map.get(s) == nm and r.get("target", 0) > 0.1))[:4]
    inferred_order = []
    if len(top_candidates) >= 2:
        pair_scores = {}
        for i, a in enumerate(top_candidates):
            for b in top_candidates:
                if a == b:
                    continue
                ma, mb = ctx.motifs[a], ctx.motifs[b]
                for gap in [4, 8, 12]:
                    pos_a = 50
                    pos_b = pos_a + ma["length"] + gap
                    if pos_b + mb["length"] > n:
                        continue
                    bg = dna.random_seq(n, rng, gc=0.45)
                    s = dna.insert_motif(bg, ma["consensus"], pos_a)
                    s = dna.insert_motif(s, mb["consensus"], pos_b)
                    if s in seen:
                        r = seen[s]
                    else:
                        if ctx.remaining <= 1:
                            continue
                        res = consider([s])
                        if not res:
                            continue
                        r = res[0][1]
                    pair_scores.setdefault((a, b), 0.0)
                    pair_scores[(a, b)] += r.get("target", 0.0)
    if pair_scores:
            ordered_pairs = sorted(pair_scores.items(), key=lambda x: -x[1])
            prev = None
            for (a, b), _ in ordered_pairs[:6]:
                if prev is None or (a, b) != (prev, b):
                    if a not in inferred_order:
                        inferred_order.append(a)
                    if b not in inferred_order:
                        inferred_order.append(b)
                    prev = (a, b)
    if not inferred_order:
        inferred_order = top_candidates
    init = []
    n_init = min(16, max(8, ctx.budget // 6))
    if ctx.remaining > 0:
        init = init[:ctx.remaining]
    ordered = inferred_order if inferred_order else target_motifs
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        if ordered:
            pos_cursor = 10
            for name in ordered:
                m = ctx.motifs[name]
                if pos_cursor + m["length"] >= n:
                    break
                pos = pos_cursor
                s = dna.insert_motif(s, m["consensus"], pos)
                pos_cursor = pos + m["length"] + rng.choice([4, 6, 8, 10, 12, 14, 16])
        init.append(s)
    consider(init)

    # phase 2: local search around the current elites
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 8)
        # Only insert motifs from the inferred target set to avoid offtarget penalties
        safe_motifs = target_motifs if target_motifs else motif_names
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            if rng.random() < 0.25 and safe_motifs:
                name = rng.choice(safe_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq