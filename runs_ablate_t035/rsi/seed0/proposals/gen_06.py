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

    # phase 1: probe individual motifs to identify target vs off-target
    probe_batch = []
    names = sorted(ctx.motifs)
    n_probe = min(len(names), ctx.budget // 3)
    for name in names[:n_probe]:
        gc = 0.45
        s = dna.random_seq(n, rng, gc=gc)
        m = ctx.motifs[name]
        pos = rng.randrange(0, n - m["length"])
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_batch.append(s)
    
    results = consider(probe_batch)
    # Identify best target motif candidates based on target channel
    target_scores = {}
    for s, rec in results:
        # Map sequence back to its motif (approximate by checking which motif is inserted)
        # Since we only inserted one per probe, we can't perfectly reverse map without more structure,
        # but we can assume the first half of probes are distinct motifs.
        pass
    
    # Simpler strategy: Rank motifs by average target channel of their probes
    # Re-evaluate: just keep the top performing sequences from probing as seed for local search
    # and filter out any that have high offtarget.

    # phase 2: local search focused on top performers, avoiding off-target motifs
    # Select top 4 from probes based on fitness, filter out high offtarget
    valid_elites = []
    for s, rec in sorted(results, key=lambda x: -x[1]["fitness"])[:4]:
        if rec["offtarget"] < 0.2:  # Heuristic threshold
            valid_elites.append(s)
    
    if not valid_elites:
        valid_elites = [max(seen, key=seen.get)] if seen else [dna.random_seq(n, rng, gc=0.45)]
    
    while ctx.remaining > 4:
        batch = []
        width = min(4, ctx.remaining // 2)
        for _ in range(width):
            parent = valid_elites[rng.randrange(len(valid_elites))]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
            # Attempt to insert a random motif, but only if it's likely target (heuristic)
            # Since we don't have a clean list of "good" motifs, we rely on the mutation of the elite
            # which already contains high-scoring motifs.
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        results = consider(batch)
        if not results:
            break
        # Update elites with top new finds
        top_new = sorted(results, key=lambda x: -x[1]["fitness"])[:2]
        for s, _ in top_new:
            if s not in valid_elites:
                valid_elites.append(s)
                if len(valid_elites) > 4:
                    valid_elites.pop(0)

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq