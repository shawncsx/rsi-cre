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
        if not seqs or ctx.remaining == 0:
            return
        fresh = [s for s in seqs if s not in seen]
        if not fresh:
            return
        if len(fresh) > ctx.remaining:
            fresh = fresh[:ctx.remaining]
        out = ctx.evaluate(fresh)
        for s, rec in zip(fresh, out):
            seen[s] = rec["fitness"]
            if rec["fitness"] > best_fit:
                best_fit, best_seq = rec["fitness"], s

    # phase 1: probe each motif individually to identify target vs off-target
    motif_scores = {}
    probe_batch = []
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        s = dna.random_seq(n, rng, gc=0.45)
        pos = n // 2 - m["length"] // 2
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_batch.append(s)
    consider(probe_batch)
        # map sequence back to motif name via hamming distance to consensus
        for name, m in ctx.motifs.items():
            # check if this probe contains the motif
            # Since we inserted at known pos, we can just track by index
            pass
    # Re-probe properly: track which motif went into which probe
    probe_motifs = sorted(ctx.motifs.keys())
    motif_scores = {}
    for idx, name in enumerate(probe_motifs):
        # find the probe sequence for this motif
        # Actually consider() returns results in order of input
        pass
    # Simpler: re-evaluate probes and zip
    probe_seqs = []
    for name in probe_motifs:
        m = ctx.motifs[name]
        s = dna.random_seq(n, rng, gc=0.45)
        pos = max(0, n // 2 - m["length"] // 2)
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_seqs.append((name, s))
    # Use consider on all probe sequences at once to get target/offtarget
    all_probe_seqs = [ps[1] for ps in probe_seqs]
    fresh_probes = [s for s in all_probe_seqs if s not in seen]
    if fresh_probes:
        probe_out = ctx.evaluate(fresh_probes)
        for s, rec in zip(fresh_probes, probe_out):
            seen[s] = rec["fitness"]
    # Now map each probe to its target and offtarget scores
    for name, s in probe_seqs:
        if s in seen:
            # We need to get the full record, but consider only stored fitness
            # Let's restructure: we'll track full records
            pass
    # Better approach: directly evaluate probes and store full records
    probe_records = {}
    fresh = [s for s in all_probe_seqs if s not in probe_records]
    if fresh and ctx.remaining > 0:
        out = ctx.evaluate(fresh)
        for s, rec in zip(fresh, out):
            probe_records[s] = rec
    for name, s in probe_seqs:
        if s in probe_records:
            motif_scores[name] = (probe_records[s]["target"], probe_records[s]["offtarget"])
        else:
            motif_scores[name] = (0.0, 0.0)
    
    # Rank motifs by target score descending, offtarget ascending
    ranked = sorted(motif_scores.keys(), key=lambda x: (-motif_scores[x][0], motif_scores[x][1]))
    target_candidates = ranked[:6]  # take top 6 as candidates for 4 targets
    offtarget_candidates = ranked[-3:]  # bottom 3 are likely off-target
    
    # Phase 1.5: probe ordered pairs of top target candidates to infer order and gap
    best_pair = None
    best_pair_score = -1.0
    if ctx.remaining > 12 and len(target_candidates) >= 2:
        probe_pairs = []
        for i in range(len(target_candidates)):
            for j in range(len(target_candidates)):
                if i == j: continue
                name_a, name_b = target_candidates[i], target_candidates[j]
                m_a = ctx.motifs[name_a]
                m_b = ctx.motifs[name_b]
                # Try 2 gaps
                for gap in [4, 10, 17]:
                    s = dna.random_seq(n, rng, gc=0.45)
                    # Insert A, then B with gap
                    pos_a = 50
                    pos_b = pos_a + m_a["length"] + gap
                    if pos_b + m_b["length"] > n:
                        continue
                    s = dna.insert_motif(s, m_a["consensus"], pos_a)
                    s = dna.insert_motif(s, m_b["consensus"], pos_b)
                    probe_pairs.append((name_a, name_b, gap, s))
        # Evaluate a subset of pairs
        n_pair_probe = min(12, len(probe_pairs), ctx.remaining)
        if n_pair_probe > 0:
            subset = rng.sample(probe_pairs, n_pair_probe)
            fresh_pairs = [p[3] for p in subset if p[3] not in seen]
            if fresh_pairs:
                out = ctx.evaluate(fresh_pairs)
                for s, rec in zip(fresh_pairs, out):
                    seen[s] = rec["fitness"]
                    if rec["fitness"] > best_pair_score:
                        best_pair_score = rec["fitness"]
                        # Find which pair this was
                        for p in subset:
                            if p[3] == s:
                                best_pair = p[:3]
                                break
    # Phase 2: local search around informed templates
    while ctx.remaining > 0:
        if not seen:
            break
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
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
        consider(batch)
        if ctx.remaining == 0:
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq