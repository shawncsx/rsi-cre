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

    # phase 1: probe motifs in isolation to identify the best anchor
    anchor_motif = None
    anchor_pos = n // 2
    probe_budget = min(16, ctx.budget // 4)
    for name in sorted(ctx.motifs):
        if ctx.remaining < 2:
            break
        m = ctx.motifs[name]
        # Test consensus in middle
        s_anchor = dna.random_seq(n, rng, gc=0.5)
        s_anchor = dna.insert_motif(s_anchor, m["consensus"], n // 2)
        out = consider([s_anchor])
        if out and out[0][1]["fitness"] > (best_fit if best_fit > 0 else -1):
            best_fit = out[0][1]["fitness"]
            best_seq = s_anchor
            anchor_motif = m
            anchor_pos = n // 2
    
    # phase 2: guided local search around the best anchor
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:4]
        if not pool:
            break
        batch = []
        # Allocate remaining budget to mutation steps
        steps = min(ctx.remaining, 32)
        for _ in range(steps):
            parent = pool[rng.randrange(len(pool))][0]
            # Mutation with a bias towards maintaining motif structure
            n_subs = rng.choice([1, 2])
            child = dna.mutate(parent, rng, n_subs=n_subs)
            
            # If we have an anchor motif, try to preserve it or add secondary motifs
            if anchor_motif and rng.random() < 0.3:
                # Keep the anchor motif intact by re-inserting it if mutated away
                # Or, add a random secondary motif if we haven't
                secondary_names = [n for n in ctx.motifs if n != anchor_motif and ctx.motifs[n] != anchor_motif]
                if secondary_names and rng.random() < 0.5:
                    sec_name = rng.choice(secondary_names)
                    sec_m = ctx.motifs[sec_name]
                    pos = rng.randrange(0, n - sec_m["length"])
                    child = dna.insert_motif(child, sec_m["consensus"], pos)
            
            child = dna.repair_gc(child, 0.50, rng, tolerance=0.05)
            batch.append(child)
            
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq