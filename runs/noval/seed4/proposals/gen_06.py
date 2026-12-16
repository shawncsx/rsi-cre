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
            if len(fresh_probe_seqs) > ctx.remaining:
                fresh_probe_seqs = fresh_probe_seqs[:ctx.remaining]
            out = ctx.evaluate(fresh_probe_seqs)
            # Build a map from sequence to record for the evaluated fresh ones
            eval_map = dict(zip(fresh_probe_seqs, out))
            for name, s in probe_seqs:
                if s in eval_map:
                    rec = eval_map[s]
                    seen[s] = rec["fitness"]
                    probe_recs[name] = rec
            
            # Rank motifs by target channel, penalize offtarget
            scored_names = []
            for name in sorted(ctx.motifs):
                if name in probe_recs:
                    target = probe_recs[name].get("target", 0.0)
                    offtarget = probe_recs[name].get("offtarget", 0.0)
                    score = target - 0.5 * offtarget
                    scored_names.append((score, name))
            
            scored_names.sort(key=lambda x: -x[0])
            top_motifs = [name for _, name in scored_names[:4]]
            
            # Probe pairwise combinations to infer order and optimal gaps
            if len(top_motifs) >= 2 and ctx.remaining > 0:
                pair_scores = {}
                for i in range(len(top_motifs)):
                    if ctx.remaining <= 0: break
                    for j in range(len(top_motifs)):
                        if ctx.remaining <= 0: break
                        if i == j: continue
                        m1, m2 = ctx.motifs[top_motifs[i]], ctx.motifs[top_motifs[j]]
                        base = dna.random_seq(n, rng, gc=0.45)
                        for gap in [4, 8, 12, 17]:
                            if ctx.remaining <= 0:
                                break
                            s1 = base
                            pos = n // 3
                            if pos + m1["length"] + gap + m2["length"] < n:
                                s1 = dna.insert_motif(s1, m1["consensus"], pos)
                                s1 = dna.insert_motif(s1, m2["consensus"], pos + m1["length"] + gap)
                            if s1 in seen:
                                continue
                            key = (top_motifs[i], top_motifs[j], gap)
                            if ctx.remaining <= 1:
                                break
                            out = ctx.evaluate([s1])
                            if out:
                                fit = out[0]["fitness"]
                                pair_scores[key] = fit
                                seen[s1] = fit
                        if ctx.remaining <= 0:
                            break
                    if ctx.remaining <= 0: break
                
                # Find best ordered pair with highest fitness
                if pair_scores:
                    best_key = max(pair_scores, key=pair_scores.get)
                    # Update top_motifs order to reflect best pair
                    best_pair = [best_key[0], best_key[1]]
                    remaining_motifs = [m for m in top_motifs if m not in best_pair]
                    top_motifs = best_pair + remaining_motifs
            
            # Build initial sequences with inferred motif order and preferred gaps
            init = []
            n_init = min(16, max(8, ctx.budget // 6))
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