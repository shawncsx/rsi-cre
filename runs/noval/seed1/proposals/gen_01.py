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

    # phase 0: probe each motif individually to identify target vs off-target
    motif_names = sorted(ctx.motifs)
    target_candidates = []
    offtarget_candidates = []
    probe_seqs = []
    probe_results = []
    
    # Use first 12 evaluations to probe each motif
    probe_budget = min(12, ctx.budget)
    for i in range(probe_budget):
        if i >= len(motif_names):
            break
        name = motif_names[i]
        m = ctx.motifs[name]
        s = dna.random_seq(n, rng, gc=0.45)
        pos = rng.randrange(0, n - m["length"])
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_seqs.append(s)
    
    if probe_seqs:
        probe_results = consider(probe_seqs)
        # Classify motifs based on target vs offtarget channels
        for s, rec in probe_results:
            # Find which motif was inserted in this sequence
            # (we don't have direct access, so we infer from the results)
            pass
        
        # Simpler: assume first few are targets, later ones may be off-target
        # but we need to be smarter. Let's evaluate all motifs separately
        # by creating a sequence with ONLY that motif
        # For now, use a heuristic: motifs that when inserted alone give 
        # high target and low offtarget are target candidates
        
        # Re-probe with cleaner isolation
        clean_probe_seqs = []
        clean_probe_results = []
        for i in range(len(motif_names)):
            if ctx.remaining <= 0:
                break
            name = motif_names[i]
            m = ctx.motifs[name]
            # Create a low-GC background and insert only this motif
            s = dna.random_seq(n, rng, gc=0.40)
            pos = n // 2
            s = dna.insert_motif(s, m["consensus"], pos)
            clean_probe_seqs.append((name, s))
        
        if clean_probe_seqs:
            clean_seqs = [s for _, s in clean_probe_seqs]
            clean_results = consider(clean_seqs)
            name_by_seq = {s: name for name, s in clean_probe_seqs}
            
            # Identify target motifs: high target, low offtarget
            for s, rec in clean_results:
                name = name_by_seq.get(s, "")
                if rec["target"] > 0.3 and rec["offtarget"] < 0.1:
                    target_candidates.append(name)
                elif rec["offtarget"] > 0.2:
                    offtarget_candidates.append(name)
        
        # If we have target candidates, probe their pairwise order
        if len(target_candidates) >= 2 and ctx.remaining > 0:
            # Try to infer order by testing all pairs at several gaps
            gap_test_seqs = []
            gap_test_results = []
            for i in range(len(target_candidates)):
                for j in range(len(target_candidates)):
                    if i == j:
                        continue
                    if ctx.remaining <= 0:
                        break
                    m1 = ctx.motifs[target_candidates[i]]
                    m2 = ctx.motifs[target_candidates[j]]
                    # Try gap of 4, 8, 12
                    for gap in [4, 8, 12]:
                        if ctx.remaining <= 0:
                            break
                        s = dna.random_seq(n, rng, gc=0.45)
                        pos1 = n // 3
                        pos2 = min(n - m2["length"] - 1, pos1 + m1["length"] + gap)
                        s = dna.insert_motif(s, m1["consensus"], pos1)
                        s = dna.insert_motif(s, m2["consensus"], pos2)
                        gap_test_seqs.append((target_candidates[i], target_candidates[j], gap, s))
            
            if gap_test_seqs:
                gap_seqs = [s for _, _, _, s in gap_test_seqs]
                gap_results = consider(gap_seqs)
                # This helps us understand which orderings work
                pass

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq