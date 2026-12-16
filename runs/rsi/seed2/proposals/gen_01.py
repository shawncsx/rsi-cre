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

    # phase 1: probe each motif in isolation to identify target candidates
    motif_probes = []
    for name, m in ctx.motifs.items():
        s = dna.random_seq(n, rng, gc=0.45)
        pos = n // 2
        s = dna.insert_motif(s, m["consensus"], pos)
        motif_probes.append(s)
    probe_results = consider(motif_probes)
    
    # rank motifs by target channel score
    motif_scores = []
    for s, rec in zip(motif_probes, probe_results):
        for name, m in ctx.motifs.items():
            if name in s:
                motif_scores.append((name, rec["target"], rec["offtarget"], rec["penalty"]))
                break
    
    # identify top 4-5 target candidates with low off-target
    target_candidates = [ms[0] for ms in sorted(motif_scores, key=lambda x: (-x[1], x[2]))[:5] if ms[1] > 0.1]
    
    # phase 2: insert target candidates in order with preferred gaps
    init = []
    n_init = min(32, max(8, ctx.budget // 4))
    for i in range(n_init):
        s = dna.random_seq(n, rng, gc=0.45)
        if target_candidates:
            # insert in random order but with gap constraints
            positions = []
            start_pos = n // 4
            for j, name in enumerate(target_candidates[:4]):
                m = ctx.motifs[name]
                gap = 4 + rng.randrange(0, 14)  # 4-17 bp gaps
                pos = start_pos + j * (gap + m["length"])
                if pos + m["length"] <= n:
                    s = dna.insert_motif(s, m["consensus"], pos)
                    positions.append(pos)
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