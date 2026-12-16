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

    # phase 1: probe each motif individually to identify target candidates
    base_seq = dna.random_seq(n, rng, gc=0.45)
    base_scored = consider([base_seq])
    base_fitness = base_scored[0][1]["fitness"] if base_scored else -1.0
    target_motifs = []
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        probe = dna.insert_motif(base_seq, m["consensus"], n // 2)
        scored = consider([probe])
        if scored:
            rec = scored[0][1]
            # If adding this motif improves target channel or overall fitness, keep it
            if rec["target"] > 0.1 and rec["fitness"] >= base_fitness - 0.1:
                target_motifs.append(name)
                ctx.log(f"Found target motif candidate: {name} (target={rec['target']:.3f})")
        if ctx.remaining < 10:
            break

    if not target_motifs:
        target_motifs = list(ctx.motifs.keys())[:4] # fallback if probing failed

    # phase 2: generate elites by inserting target motifs in random order
    init = []
    n_init = min(8, max(4, ctx.budget // 16))
    for i in range(n_init):
        s = dna.random_seq(n, rng, gc=0.45)
        if target_motifs:
            # Insert the discovered target motifs
            shuffled_names = target_motifs[:]
            rng.shuffle(shuffled_names)
            num_to_insert = min(len(shuffled_names), 3)
            for name in shuffled_names[:num_to_insert]:
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                s = dna.insert_motif(s, m["consensus"], pos)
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