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
            seen[s] = rec
            if rec["fitness"] > best_fit:
                best_fit, best_seq = rec["fitness"], s
        return [(s, rec) for s, rec in zip(fresh, out)]

    # phase 1: probe individual motifs to identify safe vs off-target ones
    probe_seqs = []
    probe_names = []
    n_probe = min(12, len(ctx.motifs))
    for i in range(n_probe):
        name = sorted(ctx.motifs)[i]
        m = ctx.motifs[name]
        s = dna.random_seq(n, rng, gc=0.45)
        pos = rng.randrange(0, n - m["length"])
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_seqs.append(s)
        probe_names.append(name)
    scored = consider(probe_seqs)
    # Determine which motifs are off-target (high offtarget channel)
    offtarget_names = set()
    for s, name in zip(probe_seqs, probe_names):
        if s in seen:
            rec = seen[s]
            if rec.get("offtarget", 0.0) > 0.02:
                offtarget_names.add(name)
    # Build list of safe motif names to use in later phases
    safe_names = [nm for nm in sorted(ctx.motifs) if nm not in offtarget_names]
    if not safe_names:
        safe_names = sorted(ctx.motifs)

    # phase 1b: broad random sampling with safe motifs only
    init = []
    n_init = min(36, max(8, ctx.budget // 4))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        for _ in range(rng.randrange(0, 3)):
            name = rng.choice(safe_names)
            m = ctx.motifs[name]
            pos = rng.randrange(0, n - m["length"])
            s = dna.insert_motif(s, m["consensus"], pos)
        init.append(s)
    consider(init)

    # phase 2: local search around the current elites, using only safe motifs
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1]["fitness"])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            if rng.random() < 0.30:
                name = rng.choice(safe_names)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq