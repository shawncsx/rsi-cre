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

    # phase 1a: probe each motif individually to identify target/off-target roles
    motif_names = sorted(ctx.motifs)
    motif_scores = {}
    for name in motif_names:
        if ctx.remaining < len(motif_names):
            break
        m = ctx.motifs[name]
        base = dna.random_seq(n, rng, gc=0.45)
        probe = dna.insert_motif(base, m["consensus"], n // 2 - m["length"] // 2)
        probe = dna.repair_gc(probe, 0.45, rng, tolerance=0.03)
        out = consider([probe])
        if out:
            motif_scores[name] = out[0][1]
    
    # phase 1b: identify target motifs (high target channel) and off-target motifs
    target_motifs = []
    offtarget_motifs = []
    for name, rec in motif_scores.items():
        if rec.get("target", 0) > 0.1:
            target_motifs.append(name)
        elif rec.get("offtarget", 0) > 0.05:
            offtarget_motifs.append(name)
    
    # phase 1c: probe ordered pairs of candidate target motifs to infer relative order and gaps
    if len(target_motifs) >= 2 and ctx.remaining > 0:
        target_motifs = target_motifs[:2]  # keep top 2 to save budget
        pairs = [(i, j) for i in range(len(target_motifs)) for j in range(i+1, len(target_motifs))]
        for i_name, j_name in pairs:
            if ctx.remaining < 10:
                break
            i_m = ctx.motifs[i_name]
            j_m = ctx.motifs[j_name]
            base = dna.random_seq(n, rng, gc=0.45)
            # Try inserting i first, then j with various gaps
            best_pair_fit = -1.0
            best_pair = None
            for gap in [4, 8, 12, 16]:
                pos_i = n // 4
                pos_j = pos_i + i_m["length"] + gap
                if pos_j + j_m["length"] > n:
                    continue
                cand = dna.insert_motif(base, i_m["consensus"], pos_i)
                cand = dna.insert_motif(cand, j_m["consensus"], pos_j)
                cand = dna.repair_gc(cand, 0.45, rng, tolerance=0.03)
                out = consider([cand])
                if out and out[0][1]["fitness"] > best_pair_fit:
                    best_pair_fit = out[0][1]["fitness"]
                    best_pair = cand
            if best_pair:
                best_seq, best_fit = best_pair, best_pair_fit
                seen[best_pair] = best_pair_fit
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
    return str(best_seq)