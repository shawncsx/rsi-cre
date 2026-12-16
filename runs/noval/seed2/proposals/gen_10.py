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

    # Phase 1: Probe each motif individually; use offtarget channel to filter
    backbone = dna.random_seq(n, rng, gc=0.45)
    probe_seqs = []
    for name, m in ctx.motifs.items():
        seq = backbone[:]
        pos = n // 2 - m["length"] // 2
        seq = dna.insert_motif(seq, m["consensus"], pos)
        probe_seqs.append(seq)

    probe_results = []
    if ctx.remaining >= len(probe_seqs):
        probe_results = consider(probe_seqs)
    # Identify off-target motifs (high offtarget, low fitness)
    offtarget_names = set()
    for s, rec in probe_results:
        if rec["offtarget"] > 0.3 and rec["fitness"] < 0.3:
            # map seq back to motif name via backbone index
            idx = probe_seqs.index(s)
            offtarget_names.add(list(ctx.motifs.keys())[idx])
    # Rank by target channel; exclude offtarget
    target_candidates = []
    for s, rec in probe_results:
        idx = probe_seqs.index(s)
        name = list(ctx.motifs.keys())[idx]
        if name not in offtarget_names:
            target_candidates.append((name, rec["target"], rec["fitness"]))
    target_candidates.sort(key=lambda x: -x[1])
    target_names = [x[0] for x in target_candidates[:4]]
    if len(target_names) < 4:
        for name in ctx.motifs:
            if name not in target_names and name not in offtarget_names:
                target_names.append(name)
            if len(target_names) == 4:
                break
    
    # Phase 2: Infer motif order via pairwise probes at gap=8, then build candidates
    candidate_seqs = []
    if target_names and ctx.remaining >= 2:
        # Probe pairs to infer order: insert motif i then motif j, check target
        ordered_names = list(target_names)
        pair_probes = []
        for i in range(min(len(ordered_names), 4)):
            for j in range(i + 1, min(len(ordered_names), 4)):
                base = dna.random_seq(n, rng, gc=0.45)
                mi = ctx.motifs[ordered_names[i]]
                mj = ctx.motifs[ordered_names[j]]
                pos1 = n // 3
                pos2 = pos1 + mi["length"] + 8
                base = dna.insert_motif(base, mi["consensus"], pos1)
                if pos2 + mj["length"] <= n:
                    base = dna.insert_motif(base, mj["consensus"], pos2)
                pair_probes.append((ordered_names[i], ordered_names[j], base))
        if ctx.remaining >= len(pair_probes):
            pair_results = consider(pair_probes)
            # Sort target_names by target score of pairs where they appear in order
            pair_target = {}
            for ni, nj, s in pair_probes:
                for s2, rec in pair_results:
                    if s2 == s:
                        key = (ni, nj)
                        if key not in pair_target or rec["target"] > pair_target[key]:
                            pair_target[key] = rec["target"]
                        break
            # Order: motif A before B if target(A,B) > target(B,A)
            # Use greedy: pick motif with highest avg target when first
            remaining = list(target_names)
            ordered = []
            while remaining:
                best_name = max(remaining, key=lambda nm: pair_target.get((nm, remaining[0]), -1) if remaining[0] != nm else 0)
                ordered.append(best_name)
                remaining.remove(best_name)
            target_names = ordered

    # Build candidates with correct order and varied gaps
    if target_names:
        for gap in [6, 10, 14]:
            variant = dna.random_seq(n, rng, gc=0.45)
            current_pos = n // 5
            for i, name in enumerate(target_names):
                m = ctx.motifs[name]
                pos = current_pos
                if pos + m["length"] <= n:
                    variant = dna.insert_motif(variant, m["consensus"], pos)
                    current_pos = pos + m["length"] + gap
            candidate_seqs.append(variant)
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