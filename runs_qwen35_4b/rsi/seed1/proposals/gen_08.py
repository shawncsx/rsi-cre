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

    # phase 1: broad random sampling with varied GC and greedy motif insertion
    init = []
    n_init = min(2, max(1, ctx.budget // 6))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        # Greedily insert the best motif at each position to probe which motifs are rewarded
        for _ in range(2):
            best_gain = -float('inf')
            best_name = None
            best_pos = None
            for name in sorted(ctx.motifs):
                m = ctx.motifs[name]
                for pos in range(n - m["length"]):
                    temp_s = dna.insert_motif(s, m["consensus"], pos)
                    # Evaluate only the modified sequence to estimate gain
                    temp_score = 0.0
                    try:
                        res = ctx.evaluate([temp_s])
                        temp_score = res[0]["fitness"]
                    except:
                        continue
                    gain = temp_score - dna.gc_content(s) * 2 # rough proxy for score
                    if gain > best_gain:
                        best_gain = gain
                        best_name = name
                        best_pos = pos
            if best_name is not None and best_pos is not None:
                s = dna.insert_motif(s, ctx.motifs[best_name]["consensus"], best_pos)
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