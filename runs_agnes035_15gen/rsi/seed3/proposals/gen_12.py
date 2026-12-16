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
    n_init = min(32, max(8, ctx.budget // 4))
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

    # probe motifs to identify beneficial ones
    motif_scores = {name: 0.0 for name in ctx.motifs}
    for name in ctx.motifs:
        if ctx.remaining < 2:
            break
        m = ctx.motifs[name]
        base = dna.random_seq(n, rng, gc=0.45)
        with_motif = dna.insert_motif(base, m["consensus"], n // 2)
        # If base was already evaluated, consider() returns only new ones, 
        # but we want a fair comparison. 
        # To ensure we get both, we should check if they are in seen.
        # Simpler: just evaluate them. If one is in seen, consider returns [] for that one.
        # Let's just force evaluation of the with_motif version against the best known or a fresh base.
        # Actually, the previous logic tried to compare base vs with_motif.
        # Let's just evaluate with_motif and see if it beats the current best or adds value.
        # Better: evaluate the pair.
        fresh_seq = [s for s in [base, with_motif] if s not in seen]
        if not fresh_seq:
            continue
        results = consider(fresh_seq)
        # Map results back to base/with_motif if they were in fresh_seq
        base_fit = seen.get(base, 0.0)
        motif_fit = seen.get(with_motif, 0.0)
        if base in seen and with_motif in seen:
            motif_scores[name] = motif_fit - base_fit
    # Sort motifs by estimated benefit
    sorted_motifs = sorted(motif_scores.items(), key=lambda x: x[1], reverse=True)
    top_motifs = [name for name, _ in sorted_motifs if _ > 0][:3] or sorted(ctx.motifs)[:2]

    # phase 2: local search around the current elites with informed motif insertion
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:12]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 12)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
            # Only insert motifs if we don't risk increasing off-target
            # Use a conservative approach: only insert if it's a top motif
            if top_motifs and rng.random() < 0.3:
                # Choose the best motif to avoid off-target
                name = top_motifs[0] if top_motifs else None
                if name:
                    m = ctx.motifs[name]
                    # Place motif in the middle region to control spacing
                    pos = n // 3 + rng.randrange(0, n // 3)
                    child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        # Occasionally try multi-motif insertion to discover synergistic orders
        if top_motifs and len(top_motifs) > 1 and ctx.remaining >= 6 and rng.random() < 0.3:
            base = dna.random_seq(n, rng, gc=0.45)
            names = rng.sample(top_motifs, 2)
            pos1 = rng.randrange(0, n // 2)
            pos2 = rng.randrange(n // 2, n - ctx.motifs[names[1]]["length"])
            multi1 = dna.insert_motif(base, ctx.motifs[names[0]]["consensus"], pos1)
            multi2 = dna.insert_motif(multi1, ctx.motifs[names[1]]["consensus"], pos2)
            multi2 = dna.repair_gc(multi2, 0.45, rng, tolerance=0.03)
            batch.append(multi2)
        results = consider(batch)
        if not results:
            break
        # Update best with any new fitnesses
        for s, rec in results:
            if rec["fitness"] > best_fit:
                best_fit, best_seq = rec["fitness"], s

    ctx.log("best=%.3f after %d evals" % (best_fit, ctx.budget - ctx.remaining))
    return best_seq