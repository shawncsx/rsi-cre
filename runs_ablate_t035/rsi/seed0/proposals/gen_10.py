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

    # phase 1: probe with single-motif insertions on varied GC to classify motifs
    n_init = min(24, max(12, ctx.budget // 5))
    motif_scores = {name: [] for name in ctx.motifs}
    init = []
    for i in range(n_init):
        gc = 0.35 + 0.15 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        if i % 2 == 0:
            # keep plain
            init.append(s)
        else:
            name = sorted(ctx.motifs)[(i // 2) % len(ctx.motifs)]
            m = ctx.motifs[name]
            pos = rng.randrange(0, n - m["length"])
            s = dna.insert_motif(s, m["consensus"], pos)
            init.append(s)
    scored = consider(init)
    # aggregate per-motif target/offtarget from scored results
    motif_avg = {name: [0.0, 0.0, 0] for name in ctx.motifs}  # target, offtarget, count
    for s, rec in scored:
        for name, m in ctx.motifs.items():
            c = m["consensus"]
            # check if motif appears in s (simple substring for exact consensus)
            if c in s:
                motif_avg[name][0] += rec["target"]
                motif_avg[name][1] += rec["offtarget"]
                motif_avg[name][2] += 1
    # rank motifs by (target/avg - offtarget/avg), skip those with 0 count
    ranked = []
    for name in ctx.motifs:
        t, o, cnt = motif_avg[name]
        if cnt == 0:
            continue
        ranked.append((name, t / cnt - o / cnt))
    ranked.sort(key=lambda x: -x[1])
    top_motifs = [r[0] for r in ranked[:6]]  # keep top 6 candidates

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