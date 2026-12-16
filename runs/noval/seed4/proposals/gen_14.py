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
            # Limit batch size to available budget
            max_batch = min(len(fresh_probe_seqs), max(1, ctx.remaining // 2))
            fresh_probe_seqs = fresh_probe_seqs[:max_batch]
            out = ctx.evaluate(fresh_probe_seqs)
            for (name, s), rec in zip(probe_seqs, out):
                if s in seen:
                    continue
                seen[s] = rec["fitness"]
                probe_recs[name] = rec
            
            # Rank motifs by target channel minus offtarget penalty
            scored_names = []
            for name in sorted(ctx.motifs):
                if name in probe_recs:
                    target = probe_recs[name].get("target", 0.0)
                    offtarget = probe_recs[name].get("offtarget", 0.0)
                    score = target - 0.5 * offtarget
                    scored_names.append((score, name))
            
            scored_names.sort(key=lambda x: -x[0])
            top_motifs = [name for _, name in scored_names[:4]]
            # Probe all 24 orderings of the top 4 motifs at a fixed mid-gap
            import itertools
            best_order = top_motifs  # fallback
            best_order_fit = -1.0
            order_probe_seqs = []
            for perm in itertools.permutations(top_motifs):
                if ctx.remaining <= 2 or len(order_probe_seqs) >= 4:
                    break
                s = dna.random_seq(n, rng, gc=0.45)
                pos = 15
                for name in perm:
                    m = ctx.motifs[name]
                    if pos + m["length"] >= n:
                        break
                    s = dna.insert_motif(s, m["consensus"], pos)
                    pos += m["length"] + 8  # mid-range gap
                order_probe_seqs.append((perm, s))
            if order_probe_seqs:
                fresh_opp = [s for _, s in order_probe_seqs if s not in seen]
                if fresh_opp:
                    # Limit batch size to available budget
                    max_batch = min(len(fresh_opp), max(1, ctx.remaining // 2))
                    fresh_opp = fresh_opp[:max_batch]
                    out = ctx.evaluate(fresh_opp)
                    for (perm, s), rec in zip(order_probe_seqs, out):
                        if s in seen:
                            continue
                        seen[s] = rec["fitness"]
                        if rec["fitness"] > best_order_fit:
                            best_order_fit = rec["fitness"]
                            best_order = list(perm)
            top_motifs = best_order
        
            # Build initial sequences: try 5 gap values around the mid-gap for the best order
            init = []
            n_init = min(16, max(8, ctx.budget // 8))
            gaps = [5, 8, 11, 14, 17]
            for i in range(n_init):
                s = dna.random_seq(n, rng, gc=0.45)
                pos = 12 + rng.randrange(0, 10)
                for j, name in enumerate(top_motifs):
                    if j < len(gaps):
                        gap = gaps[j]
                    else:
                        gap = 8
                    if pos + len(ctx.motifs[name]["consensus"]) >= n:
                        break
                    s = dna.insert_motif(s, ctx.motifs[name]["consensus"], pos)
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
            # Limit batch size to respect remaining budget
            width = min(ctx.remaining, 8)
            for _ in range(width):
                if ctx.remaining <= 0:
                    break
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
            if not batch:
                break
            if not consider(batch):
                break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq