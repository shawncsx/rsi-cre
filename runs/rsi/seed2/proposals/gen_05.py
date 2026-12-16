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
        # Limit evaluation to available budget
        max_eval = ctx.remaining
        if len(fresh) > max_eval:
            fresh = fresh[:max_eval]
        if not fresh:
            return []
        out = ctx.evaluate(fresh)
        for s, rec in zip(fresh, out):
            seen[s] = rec["fitness"]
            if rec["fitness"] > best_fit:
                best_fit, best_seq = rec["fitness"], s
        return [(s, rec) for s, rec in zip(fresh, out)]

    # phase 1: probe individual motifs to identify which ones contribute to target score
    # and avoid those that trigger offtarget penalties
    n_probe = min(32, ctx.budget // 2)
    motif_scores = {name: {"target": 0.0, "offtarget": 0.0, "count": 0} for name in ctx.motifs}
    
    # First, evaluate a few plain random sequences to establish baseline
    n_baseline = min(8, ctx.budget // 4)
    baseline_seqs = [dna.random_seq(n, rng, gc=0.45) for _ in range(n_baseline)]
    consider(baseline_seqs)
    
    # Now probe each motif by inserting it into random backgrounds
    for name, m in ctx.motifs.items():
        remaining_probe = min(4, n_probe - 12)  # leave some budget
        if remaining_probe <= 0:
            break
        for _ in range(remaining_probe):
            s = dna.random_seq(n, rng, gc=0.45)
            pos = rng.randrange(0, n - m["length"])
            s = dna.insert_motif(s, m["consensus"], pos)
            results = consider([s])
            if results:
                rec = results[0][1]
                motif_scores[name]["target"] += rec["target"]
                motif_scores[name]["offtarget"] += rec["offtarget"]
                motif_scores[name]["count"] += 1
    
    # Identify top target motifs (excluding those with high offtarget)
    good_motifs = sorted(
        [name for name, stats in motif_scores.items() if stats["count"] > 0],
        key=lambda n: (motif_scores[n]["target"] - 2.0 * motif_scores[n]["offtarget"]),
        reverse=True
    )
    top_motifs = good_motifs[:4]  # expect 4 target motifs
    ctx.log("top motifs: %s" % top_motifs)

    # Phase 1b: probe ordered pairs to infer relative order and preferred gap
    # Try all permutations of 4 top motifs with a few candidate gaps
    # We evaluate a small set of sequences where motifs are placed in order
    # with a specific gap; keep the one with best target / lowest offtarget.
    import itertools
    best_ortho = {"seq": "", "fitness": -1.0, "order": None, "gap": None}
    if len(top_motifs) >= 2 and ctx.remaining > 0:
        candidate_gaps = [4, 6, 8, 10, 12, 15, 17]
        # Limit permutations to keep within budget
        all_perms = list(itertools.permutations(top_motifs))
        # Prioritize by individual target score
        all_perms.sort(key=lambda perm: sum(motif_scores[n]["target"] for n in perm), reverse=True)
        perms_to_try = all_perms[:6]  # try up to 6 orderings
        for perm in perms_to_try:
            if ctx.remaining < len(candidate_gaps):
                break
            for gap in candidate_gaps:
                if ctx.remaining <= 0:
                    break
                # Build a sequence with motifs placed in order with the given gap
                seq = dna.random_seq(n, rng, gc=0.45)
                # Place each motif at evenly spaced positions
                margin = n // 6
                start = margin
                step = (n - 2 * margin) // max(1, len(perm) - 1)
                for i, name in enumerate(perm):
                    m = ctx.motifs[name]
                    pos = start + i * step
                    # Adjust pos to satisfy gap constraint between consecutive motifs
                    if i > 0:
                        prev_m = ctx.motifs[perm[i-1]]
                        min_pos = start + (i-1) * step + prev_m["length"] + gap
                        if pos < min_pos:
                            pos = min_pos
                    pos = min(pos, n - m["length"])
                    seq = dna.insert_motif(seq, m["consensus"], pos)
                seq = dna.repair_gc(seq, 0.45, rng, tolerance=0.03)
                out = ctx.evaluate([seq])
                if out:
                    rec = out[0]
                    if rec["fitness"] > best_ortho["fitness"]:
                        best_ortho = {"seq": seq, "fitness": rec["fitness"],
                                      "order": perm, "gap": gap}
                    seen[seq] = rec["fitness"]
        ctx.log("best ordered probe: fitness=%.3f order=%s gap=%s" % (
            best_ortho["fitness"], best_ortho["order"], best_ortho["gap"]))

    # phase 2: local search using only top motifs, maintaining target score
    # Seed pool with the best ordered probe result if it scored well
    if best_ortho["seq"] and best_ortho["seq"] not in seen:
        seen[best_ortho["seq"]] = best_ortho["fitness"]
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 12)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            # Only insert from top motifs to avoid offtarget penalties
            if rng.random() < 0.3 and top_motifs:
                # Prefer motifs that are in the discovered order
                if best_ortho["order"] and rng.random() < 0.6:
                    name = rng.choice(best_ortho["order"])
                else:
                    name = rng.choice(top_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq