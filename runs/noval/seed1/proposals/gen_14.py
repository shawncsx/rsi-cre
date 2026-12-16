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

    # phase 1: probe individual motifs to identify high-reward ones
    init = []
    n_init = min(48, max(8, ctx.budget // 4))
    for i in range(n_init):
        gc = 0.40 + 0.05 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        if i < len(ctx.motifs):
            name = sorted(ctx.motifs)[i]
            m = ctx.motifs[name]
            pos = rng.randrange(0, n - m["length"])
            s = dna.insert_motif(s, m["consensus"], pos)
        else:
            for _ in range(rng.randrange(0, 2)):
                name = rng.choice(sorted(ctx.motifs))
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                s = dna.insert_motif(s, m["consensus"], pos)
        init.append(s)
    scored = consider(init)
    
    # Identify top 4 motifs by (fitness - offtarget) to prioritize high-reward, low-risk motifs
    motif_scores = {}
    for s, rec in scored:
        for name in ctx.motifs:
            if ctx.motifs[name]["consensus"] in s:
                # Assume off-target penalty is already reflected in fitness, but we can be safer
                # by using fitness directly if off-target isn't separable, but here we know
                # 'offtarget' key exists. We want motifs that contribute to fitness without
                # causing off-target hits.
                motif_scores.setdefault(name, []).append(rec["fitness"])
    
    # Filter out motifs that consistently lead to low fitness or high penalty if we could see it.
    # Since we only have 'fitness', we assume off-target penalties are baked in.
    # To be more robust, we can check if any sequence containing a motif has high off-target.
    # But the prompt says evaluate returns 'offtarget' too. Let's use it.
    motif_risk = {}
    for s, rec in scored:
        for name in ctx.motifs:
            if ctx.motifs[name]["consensus"] in s:
                motif_risk.setdefault(name, []).append(rec["offtarget"])
                
    def motif_quality(name):
        if name in motif_scores:
            avg_fit = sum(motif_scores[name]) / len(motif_scores[name])
        else:
            avg_fit = -1.0
        if name in motif_risk:
            avg_off = sum(motif_risk[name]) / len(motif_risk[name])
        else:
            avg_off = 0.0
        return avg_fit - avg_off

    ranked_motifs = sorted(ctx.motifs.keys(), key=motif_quality, reverse=True)
    preferred_names = ranked_motifs[:4] if ranked_motifs else sorted(ctx.motifs)

    # Infer compatible motif pairs and spacing from top-scoring sequences
    # Collect (motif_name, position) for each top-sequence
    pair_counts = {}
    spacing_samples = []
    top_seqs = [s for s, f in sorted(seen.items(), key=lambda kv: -kv[1])[:16]]
    for s in top_seqs:
        found = []
        for name in preferred_names:
            cons = ctx.motifs[name]["consensus"]
            # Find all occurrences
            start = 0
            while True:
                idx = s.find(cons, start)
                if idx == -1:
                    break
                found.append((name, idx))
                start = idx + 1
        found.sort(key=lambda x: x[1])
        for i in range(len(found)):
            for j in range(i + 1, len(found)):
                a, pa = found[i]
                b, pb = found[j]
                key = tuple(sorted([a, b]))
                pair_counts[key] = pair_counts.get(key, 0) + 1
                if pb - pa >= 0 and (a != b):
                    spacing_samples.append((key, pb - pa))
    
    # Determine preferred gaps: median spacing for frequent pairs
    from collections import defaultdict
    spacing_by_pair = defaultdict(list)
    for key, gap in spacing_samples:
        spacing_by_pair[key].append(gap)
    
    def preferred_gap(pair_key):
        if pair_key in spacing_by_pair:
            gaps = spacing_by_pair[pair_key]
            return int(statistics.median(gaps)) if gaps else 50
        return 50  # default

    # phase 2: local search around the current elites with ordered motif placement
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            if rng.random() < 0.65:
                # Pick two compatible motifs from preferred_names
                if len(preferred_names) >= 2:
                    n1, n2 = rng.sample(preferred_names[:4], 2)
                    m1 = ctx.motifs[n1]
                    m2 = ctx.motifs[n2]
                    gap = preferred_gap(tuple(sorted([n1, n2])))
                    # Place n1 first, then n2 after the gap
                    pos1 = rng.randrange(0, max(1, n - m1["length"] - gap - m2["length"]))
                    pos2 = pos1 + m1["length"] + gap
                    if pos2 + m2["length"] <= n:
                        child = dna.insert_motif(child, m1["consensus"], pos1)
                        child = dna.insert_motif(child, m2["consensus"], pos2)
                    else:
                        pos2 = rng.randrange(0, n - m2["length"])
                        child = dna.insert_motif(child, m1["consensus"], rng.randrange(0, n - m1["length"]))
                        child = dna.insert_motif(child, m2["consensus"], pos2)
                else:
                    name = rng.choice(preferred_names)
                    m = ctx.motifs[name]
                    pos = rng.randrange(0, n - m["length"])
                    child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.48, rng, tolerance=0.05)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq