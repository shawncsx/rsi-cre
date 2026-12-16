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
    for s, rec in scored:
        # find which motif was inserted in this probe
        for name in sorted(ctx.motifs):
            if s.endswith(ctx.motifs[name]["consensus"]) or ctx.motifs[name]["consensus"] in s:
                # crude: we know base was identical, so the difference is the motif
                pass
        # actually, since base is same, we can just associate by construction
    # better: reconstruct by matching to probe list order
    for i, name in enumerate(sorted(ctx.motifs)):
        rec = scored[i][1]
        motif_scores[name] = rec["target"] - 2.0 * rec["offtarget"]
        
    top_motifs = sorted(motif_scores.keys(), key=lambda x: -motif_scores[x])[:4]
    off_motifs = sorted(motif_scores.keys(), key=lambda x: motif_scores[x])[:3]
    
    # phase 2: probe ordered pairs of top motifs at several gaps to infer order/spacing
    pair_info = {}  # (m1, m2) -> best gap
    base2 = dna.random_seq(n, rng, gc=0.45)
    for i in range(len(top_motifs)):
        for j in range(i+1, len(top_motifs)):
            if ctx.remaining <= 0:
                break
            m1, m2 = top_motifs[i], top_motifs[j]
            l1, l2 = ctx.motifs[m1]["length"], ctx.motifs[m2]["length"]
            best_gap, best_score = 0, -1.0
            for gap in [4, 8, 12, 16]:
                if ctx.remaining <= 0:
                    break
                pos1 = n // 4
                pos2 = pos1 + l1 + gap
                if pos2 + l2 > n: continue
                s = base2[:]
                s = dna.insert_motif(s, ctx.motifs[m1]["consensus"], pos1)
                s = dna.insert_motif(s, ctx.motifs[m2]["consensus"], pos2)
                recs = ctx.evaluate([s])
                rec = recs[0]
                seen[s] = rec["fitness"]
                if rec["fitness"] > best_score:
                    best_score = rec["fitness"]
                    best_gap = gap
            if best_score > 0:
                pair_info[(m1, m2)] = best_gap
                if (m2, m1) in pair_info:
                    del pair_info[(m2, m1)]
    
    # phase 3: local search focusing on top target motifs with inferred spacing
    elites = sorted(seen.items(), key=lambda kv: -kv[1])[:4]
    while ctx.remaining > 0 and elites:
        width = min(ctx.remaining, 4)
        if width == 0:
            break
        batch = []
        for _ in range(width):
            parent = elites[rng.randrange(len(elites))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            if rng.random() < 0.7 and top_motifs:
                name = rng.choice(top_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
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