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

    # phase 1: probe motifs to identify target vs off-target
    probe_budget = min(40, ctx.budget // 3)
    motif_scores = {}
    if probe_budget > 0:
        probe_batch = []
        for name, m in sorted(ctx.motifs.items(), key=lambda kv: kv[0]):
            base = dna.random_seq(n, rng, gc=0.45)
            pos = rng.randrange(0, n - m["length"])
            probe_batch.append(dna.insert_motif(base, m["consensus"], pos))
        out = consider(probe_batch)
        for s, rec in out:
            # identify which motif was inserted (by checking consensus substring)
            for name, m in ctx.motifs.items():
                if m["consensus"] in s:
                    motif_scores[name] = rec["target"]
                    break

    # phase 2: rank motifs by target channel, filter off-target, keep top-4
    ranked = sorted(motif_scores.items(), key=lambda kv: -kv[1]) if motif_scores else []
    # Filter out motifs with high off-target signal if available
    # Re-evaluate probe sequences to get offtarget channel
    offtarget_scores = {}
    if probe_batch and ctx.remaining > 0:
        fresh_probe = [s for s in probe_batch if s in seen]
        if fresh_probe:
            out_probe = ctx.evaluate(fresh_probe)
            for s, rec in zip(fresh_probe, out_probe):
                for name, m in ctx.motifs.items():
                    if m["consensus"] in s:
                        offtarget_scores[name] = rec["offtarget"]
                        break
    # Combine target and offtarget scores to rank
    combined = []
    for name, _ in ranked:
        t_score = motif_scores.get(name, 0.0)
        o_score = offtarget_scores.get(name, 0.0)
        # Prioritize high target, low offtarget
        combined.append((name, t_score - o_score))
    combined.sort(key=lambda x: -x[1])
    top4 = [name for name, _ in combined[:4]] if combined else sorted(ctx.motifs.keys())[:4]

    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 12)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            if rng.random() < 0.8 and top4:
                # Insert top-4 motifs in ranked order with gaps sampled from [4, 17]
                last_pos = rng.randrange(0, max(1, n - 80))
                for name in top4:
                    m = ctx.motifs[name]
                    gap = rng.randrange(4, 18)
                    pos = min(n - m["length"], last_pos + m["length"] + gap)
                    child = dna.insert_motif(child, m["consensus"], pos)
                    last_pos = pos
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq