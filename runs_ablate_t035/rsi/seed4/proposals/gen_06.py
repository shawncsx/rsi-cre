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
    
    # probe ordered pairs to infer correct order and gap
    gaps = [4, 8, 12, 16]
    pair_scores = []
    # Limit pair exploration to conserve budget
    max_pairs = min(ctx.remaining, 8)
    count = 0
    for i in range(len(top_motifs)):
        if count >= max_pairs:
            break
        for j in range(len(top_motifs)):
            if count >= max_pairs:
                break
            if i == j:
                continue
            gap = gaps[count % len(gaps)]
            base = dna.random_seq(n, rng, gc=0.45)
            m1 = ctx.motifs[top_motifs[i]]
            m2 = ctx.motifs[top_motifs[j]]
            start = rng.randrange(0, max(1, n - m1["length"] - m2["length"] - gap - 2))
            p1 = start
            p2 = start + m1["length"] + gap
            if p2 + m2["length"] <= n:
                seq = dna.insert_motif(base, m1["consensus"], p1)
                seq = dna.insert_motif(seq, m2["consensus"], p2)
                seq = dna.repair_gc(seq, 0.45, rng, tolerance=0.03)
                res = consider([seq])
                if res:
                    rec = res[0][1]
                    pair_scores.append((top_motifs[i], top_motifs[j], gap, rec))
                    count += 1
    # pick best pair order per adjacent slot using target - offtarget
    # find best ordering by scanning all 4! permutations is too expensive;
    # instead greedily build order: start with motif that has best single-pair target
    single_best = {}
    for name in top_motifs:
        candidates = [ps for ps in pair_scores if ps[0] == name]
        if candidates:
            best_rec = max(candidates, key=lambda x: x[3]["target"] - 2.0 * x[3]["offtarget"])
            single_best[name] = best_rec[3]["target"] - 2.0 * best_rec[3]["offtarget"]
        else:
            single_best[name] = -999.0
    # greedy order: pick motif with highest single best first, then next best that pairs well
    ordered = []
    remaining_set = set(top_motifs)
    for _ in range(4):
        best_name, best_val = None, -9999
        for nm in remaining_set:
            if not ordered:
                val = single_best.get(nm, -9999)
            else:
                prev = ordered[-1]
                candidates = [ps for ps in pair_scores if ps[0] == prev and ps[1] == nm]
                if candidates:
                    val = max(c, key=lambda x: x[3]["target"] - 2.0 * x[3]["offtarget"])[3]["target"] - 2.0 * candidates[0][3]["offtarget"]
                    # use the best gap
                else:
                    val = -10.0
            if val > best_val:
                best_val, best_name = val, nm
        if best_name is None:
            best_name = list(remaining_set)[0]
        ordered.append(best_name)
        remaining_set.remove(best_name)
    # build final structured seq with inferred order and best gap per pair
    base = dna.random_seq(n, rng, gc=0.45)
    positions = []
    start = rng.randrange(0, 5)
    for i in range(len(ordered)):
        if i == 0:
            pos = start
        else:
            prev_m = ctx.motifs[ordered[i-1]]
            candidates = [ps for ps in pair_scores if ps[0] == ordered[i-1] and ps[1] == ordered[i]]
            if candidates:
                best = max(candidates, key=lambda x: x[3]["target"] - 2.0 * x[3]["offtarget"])
                gap = best[2]
            else:
                gap = 8
            pos = positions[-1][0] + prev_m["length"] + gap
        m = ctx.motifs[ordered[i]]
        if pos + m["length"] <= n:
            positions.append((pos, ordered[i]))
    for pos, name in sorted(positions, key=lambda x: x[0]):
        base = dna.insert_motif(base, ctx.motifs[name]["consensus"], pos)
    base = dna.repair_gc(base, 0.45, rng, tolerance=0.03)
    consider([base])

    # phase 2: local search around the current elites
    # keep 1 eval for the final candidate if needed
    while ctx.remaining > 2:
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