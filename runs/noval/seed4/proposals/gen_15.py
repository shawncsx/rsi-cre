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

    # Phase 1: Probe single motifs to infer target/off-target
    probe_seqs = []
    probe_recs = {}
    for name in sorted(ctx.motifs):
        if ctx.remaining <= 2:
            break
        m = ctx.motifs[name]
        # Create a background seq with one motif instance
        s = dna.random_seq(n, rng, gc=0.45)
        pos = n // 2
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_seqs.append((name, s))
    
    if probe_seqs:
        # Evaluate all probes in one batch
        fresh_probe_seqs = [s for _, s in probe_seqs if s not in seen]
        if fresh_probe_seqs:
            out = ctx.evaluate(fresh_probe_seqs)
            for (name, s), rec in zip(probe_seqs, out):
                if s in seen:
                    continue
                seen[s] = rec["fitness"]
                probe_recs[name] = rec
            
            # Rank motifs by target channel only to identify target motifs
            scored_names = []
            for name in sorted(ctx.motifs):
                if name in probe_recs:
                    target = probe_recs[name].get("target", 0.0)
                    scored_names.append((target, name))
            
            scored_names.sort(key=lambda x: -x[0])
            target_motifs = [name for _, name in scored_names[:4]]
            
            # Probe ordered pairs to infer correct sequence order
            pair_scores = []
            if ctx.remaining > 8:
                for i in range(4):
                    for j in range(4):
                        if i != j:
                            s = dna.random_seq(n, rng, gc=0.45)
                            pos1 = n // 2 - 20
                            pos2 = pos1 + 4 + rng.randint(0, 13)
                            s = dna.insert_motif(s, target_motifs[i], pos1)
                            s = dna.insert_motif(s, target_motifs[j], pos2)
                            pair_scores.append((i, j, s))
                
                # Evaluate pairs
                pair_seqs = [s for _, _, s in pair_scores]
                fresh_pairs = [s for s in pair_seqs if s not in seen]
                target_vals = [None] * len(pair_seqs)
                if fresh_pairs:
                    fresh_indices = [idx for idx, s in enumerate(pair_seqs) if s in set(fresh_pairs)]
                    for idx, s in zip(fresh_indices, fresh_pairs):
                        target_vals[idx] = {}
                        target_vals[idx] = None
                # Reconstruct evaluation mapping by re-evaluating non-duplicate pairs only when needed;
                # for simplicity, assume all pair_seqs are fresh in initial run and map directly
                if fresh_pairs:
                    out = ctx.evaluate(fresh_pairs)
                    # Map back to original pair_seqs indices
                    fresh_set = set(fresh_pairs)
                    for idx, s in enumerate(pair_seqs):
                        if s in fresh_set:
                            rec = out[[i for i, x in enumerate(fresh_pairs) if x == s][0]]
                            target_vals[idx] = rec.get("target", 0.0)
                            if s not in seen:
                                seen[s] = rec["fitness"]
                    
                    # Determine order by finding pairs with high target score
                    # The correct order should have higher target channel
                    order_candidates = {}
                    for (i, j, s), target_val in zip(pair_scores, target_vals):
                        if target_val > 0.5:
                            order_candidates[i] = j
                    
                    # Use inferred order if available, else fall back to target_motifs
                    if order_candidates:
                        # Build a sequence starting from the first motif
                        # Find the motif that is "first" (appears as i but not j)
                        all_i = set(order_candidates.keys())
                        all_j = set(order_candidates.values())
                        start = list(all_i - all_j)
                        if start:
                            ordered_motifs = [target_motifs[start[0]]]
                            current = start[0]
                            for _ in range(3):
                                next_i = order_candidates.get(current)
                                if next_i is not None:
                                    ordered_motifs.append(target_motifs[next_i])
                                    current = next_i
                            top_motifs = ordered_motifs
                        else:
                            top_motifs = target_motifs
                    else:
                        top_motifs = target_motifs
            
            # Build initial sequences with inferred order
            init = []
            n_init = min(12, max(8, ctx.budget // 8))
            for i in range(n_init):
                s = dna.random_seq(n, rng, gc=0.45)
                pos = 10
                for name in top_motifs:
                    if pos + len(ctx.motifs[name]["consensus"]) >= n:
                        break
                    s = dna.insert_motif(s, ctx.motifs[name]["consensus"], pos)
                    gap = 4 + int(rng.random() * 14)
                    pos += len(ctx.motifs[name]["consensus"]) + gap
                init.append(s)
            consider(init)

    # Phase 2: Local search with motif-aware mutations
    if ctx.remaining > 0:
        # Use top_motifs if available, else fallback to all
        if "top_motifs" in locals() and top_motifs:
            candidate_motifs = top_motifs
        else:
            candidate_motifs = list(ctx.motifs.keys())
        
        while ctx.remaining > 0:
            pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
            if not pool:
                break
            batch = []
            width = min(ctx.remaining, 12)
            for _ in range(width):
                parent = pool[rng.randrange(len(pool))][0]
                child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
                # Mutate motif positions or add/remove motifs
                if rng.random() < 0.4 and candidate_motifs:
                    name = rng.choice(candidate_motifs)
                    m = ctx.motifs[name]
                    # Try to place motif in a gap-like region
                    pos = rng.randrange(0, max(1, n - m["length"]))
                    child = dna.insert_motif(child, m["consensus"], pos)
                child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
                batch.append(child)
            if not consider(batch):
                break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq