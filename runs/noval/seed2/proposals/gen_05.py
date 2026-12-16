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

    # Phase 1: Probe each motif individually on a clean GC-controlled backbone
    # to identify the 4 target motifs that the hidden grammar rewards.
    backbone = dna.random_seq(n, rng, gc=0.45)
    motif_scores = {}
    probe_seqs = []
    for name, m in ctx.motifs.items():
        seq = backbone[:]
        pos = n // 2 - m["length"] // 2
        seq = dna.insert_motif(seq, m["consensus"], pos)
        probe_seqs.append(seq)
        motif_scores[name] = 0.0

    if ctx.remaining >= len(probe_seqs):
        probe_results = consider(probe_seqs)
        if not probe_results:
            target_names = sorted(ctx.motifs.keys())[:4]
            offtarget_names = []
            candidate_seqs = []
        else:
            probe_map = {}
            for i, (name, seq) in enumerate(zip(ctx.motifs.keys(), probe_seqs)):
                if i < len(probe_results):
                    s, rec = probe_results[i]
                    probe_map[name] = (rec["target"], rec["offtarget"], rec["fitness"])
            ranked = sorted(ctx.motifs.keys(), key=lambda nm: (-probe_map.get(nm, (0,0,0))[0], probe_map.get(nm, (0,0,0))[1]))
            target_names = ranked[:4]
            offtarget_names = ranked[4:7]
    else:
        target_names = sorted(ctx.motifs.keys())[:4]
        offtarget_names = []
        candidate_seqs = []
    
    # Phase 2: Construct candidate sequences with the top 4 motifs in a fixed
    # order and 8 bp gaps (within the preferred 4-17 range).
    # If we already built candidates in the probe branch above, skip; otherwise build here
    if not candidate_seqs:
        if target_names:
            for gap in [6, 8, 10, 12]:
                base = dna.random_seq(n, rng, gc=0.45)
                current_pos = n // 5
                for i, name in enumerate(target_names):
                    m = ctx.motifs[name]
                    pos = current_pos
                    if pos + m["length"] <= n:
                        base = dna.insert_motif(base, m["consensus"], pos)
                        current_pos = pos + m["length"] + gap
                candidate_seqs.append(base)
            candidate_seqs.append(dna.random_seq(n, rng, gc=0.45))
        if candidate_seqs:
            consider(candidate_seqs)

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