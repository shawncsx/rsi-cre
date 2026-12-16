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

    # phase 1: broad random sampling with varied GC and 0-2 random motifs
    init = []
    n_init = min(24, max(8, ctx.budget // 8))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        for _ in range(rng.randrange(0, 3)):
            name = rng.choice(sorted(ctx.motifs))
            m = ctx.motifs[name]
            pos = rng.randrange(0, n - m["length"])
            s = dna.insert_motif(s, m["consensus"], pos)
        init.append(s)
    scored = consider(init)

    # phase 2: probe each motif individually on the best base sequence to learn which ones help
    motif_effect = {}
    base_seq = best_seq
    if ctx.remaining > len(ctx.motifs):
        for mname in sorted(ctx.motifs):
            m = ctx.motifs[mname]
            probe = dna.insert_motif(base_seq, m["consensus"], min(n // 2, n - m["length"]))
            probe = dna.repair_gc(probe, 0.45, rng, tolerance=0.03)
            if probe not in seen:
                probe_rec = ctx.evaluate([probe])
                seen[probe] = probe_rec[0]["fitness"]
                if probe_rec[0]["fitness"] > best_fit:
                    best_fit, best_seq = probe_rec[0]["fitness"], probe
            motif_effect[mname] = seen.get(probe, -1.0)

    # phase 3: local search around the current elites, biased toward high-effect motifs
    while ctx.remaining > 0:
        # Identify top motifs based on probing
        top_motifs = sorted(motif_effect.items(), key=lambda x: -x[1])[:3]
        top_names = [t[0] for t in top_motifs]
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            if rng.random() < 0.5:
                if top_names and rng.random() < 0.7:
                    # Prefer inserting high-effect motifs
                    chosen = [rng.choice(top_names)]
                else:
                    n_ins = rng.randrange(1, min(len(ctx.motifs), 2) + 1)
                    chosen = rng.sample(sorted(ctx.motifs), min(n_ins, len(ctx.motifs)))
                for mname in chosen:
                    mm = ctx.motifs[mname]
                    pos = rng.randrange(0, max(1, n - mm["length"]))
                    child = dna.insert_motif(child, mm["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq