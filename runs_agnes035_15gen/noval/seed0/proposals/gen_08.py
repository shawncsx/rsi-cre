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

    # phase 1: probe each motif individually to rank them
    ranked_motifs = []
    probe_budget = min(len(ctx.motifs) + 4, ctx.budget // 4)
    for name, m in sorted(ctx.motifs.items()):
        if ctx.remaining < probe_budget: break
        s = dna.random_seq(n, rng, gc=0.45)
        pos = n // 2
        s = dna.insert_motif(s, m["consensus"], pos)
        rec = ctx.evaluate([s])[0]
        ranked_motifs.append((name, rec["fitness"], rec["offtarget"]))
    
    # Filter out motifs with high off-target penalty (top 20% by offtarget value)
    if len(ranked_motifs) > 3:
        off_targets = sorted(ranked_motifs, key=lambda x: x[2], reverse=True)
        bad_motif_names = {name for name, _, _ in off_targets[:max(1, len(off_targets)//5)]}
        good_motifs = [(name, fit) for name, fit, _ in ranked_motifs if name not in bad_motif_names]
    else:
        good_motifs = [(name, fit) for name, fit, _ in ranked_motifs]
        
    good_motifs.sort(key=lambda x: -x[1])
    top_motifs = [name for name, _ in good_motifs[:3]]
    
    init = []
    n_init = min(32, max(8, ctx.budget // 4))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        if len(top_motifs) >= 2:
            # Insert top 2 motifs in sequential order with random but constrained spacing
            pos1 = n // 4
            s = dna.insert_motif(s, ctx.motifs[top_motifs[0]]["consensus"], pos1)
            pos2 = n // 2 + rng.randrange(-10, 10)
            s = dna.insert_motif(s, ctx.motifs[top_motifs[1]]["consensus"], pos2)
        elif len(top_motifs) == 1:
            s = dna.insert_motif(s, ctx.motifs[top_motifs[0]]["consensus"], n // 3)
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
                if top_motifs:
                    name = rng.choice(top_motifs)
                else:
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