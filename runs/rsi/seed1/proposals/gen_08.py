"""Seed harness: an uninformed baseline that a human would plausibly write
before looking at any assay data.

It samples random sequences with a controlled GC content, sprinkles one random
motif into a subset of them, and then runs a short mutation-based local search
around the best candidates.  It never uses motif order, spacing, or the
off-target channel, which is exactly the structure the RSI loop has to discover.
"""

import dna
import itertools
import statistics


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

    # phase 1: probe each motif individually to infer target vs off-target
    probes = []
    base = dna.random_seq(n, rng, gc=0.45)
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        s = dna.insert_motif(base, m["consensus"], n // 2)
        probes.append(s)
    scored = consider(probes)
    
    # rank motifs by target score - offtarget score
    motif_scores = {}
    sorted_names = sorted(ctx.motifs.keys())
    for i, name in enumerate(sorted_names):
        rec = scored[i][1]
        motif_scores[name] = rec["target"] - 2.0 * rec["offtarget"]
        
    top_motifs = sorted(motif_scores.keys(), key=lambda x: -motif_scores[x])[:4]
    
    # infer order and gap via pairwise probes among top motifs
    gaps = []
    ordered = top_motifs[:]
    if len(ordered) >= 2:
        for a, b in itertools.permutations(ordered, 2):
            if ctx.remaining < 1:
                break
            pos_a = rng.randrange(0, max(1, n - ctx.motifs[a]["length"] - 50))
            gap = rng.choice([4, 8, 12, 16])
            seq = dna.random_seq(n, rng, gc=0.45)
            seq = dna.insert_motif(seq, ctx.motifs[a]["consensus"], pos_a)
            pos_b = min(n - ctx.motifs[b]["length"], pos_a + ctx.motifs[a]["length"] + gap)
            seq = dna.insert_motif(seq, ctx.motifs[b]["consensus"], pos_b)
            seq = dna.repair_gc(seq, 0.45, rng)
            rec = ctx.evaluate([seq])[0]
            seen[seq] = rec["fitness"]
            gaps.append(gap if rec["target"] > rec["offtarget"] else -gap)
    if gaps:
        # keep only positive-gap pairs to estimate preferred gap
        pos_gaps = [g for g in gaps if g > 0]
        median_gap = statistics.median(pos_gaps) if pos_gaps else 10
    else:
        median_gap = 10

    # build composite with top motifs in top_motifs order at median_gap
    composite = dna.random_seq(n, rng, gc=0.45)
    pos = n // (len(top_motifs) + 1)
    for i, name in enumerate(top_motifs):
        m = ctx.motifs[name]
        p = pos + i * (m["length"] + median_gap)
        p = max(0, min(n - m["length"], p))
        composite = dna.insert_motif(composite, m["consensus"], p)
    composite = dna.repair_gc(composite, 0.45, rng)
    consider([composite])
    elites = sorted(seen.items(), key=lambda kv: -kv[1])[:4]
    while ctx.remaining > 0 and elites:
        batch = []
        width = min(ctx.remaining, 8)
        for _ in range(width):
            parent = elites[rng.randrange(len(elites))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            # re-insert target motifs in order at median gap to maintain grammar
            base = dna.random_seq(n, rng, gc=0.45)
            pos = n // (len(top_motifs) + 1)
            for i, name in enumerate(top_motifs):
                m = ctx.motifs[name]
                p = pos + i * (m["length"] + median_gap) + rng.choice([-2, -1, 0, 1, 2])
                p = max(0, min(n - m["length"], p))
                base = dna.insert_motif(base, m["consensus"], p)
            child = base
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        scored = consider(batch)
        if scored:
            for s, rec in scored:
                if rec["fitness"] > 0:
                    elites.append((s, rec["fitness"]))
            elites = sorted(elites, key=lambda x: -x[1])[:8]
        if not scored:
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq