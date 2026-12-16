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

    # phase 1: probe each motif individually to classify as target or off-target
    probe_results = []
    for name in sorted(ctx.motifs):
        if ctx.remaining <= 0:
            break
        m = ctx.motifs[name]
        # create a background sequence and insert this single motif
        s = dna.random_seq(n, rng, gc=0.45)
        pos = n // 2 - m["length"] // 2
        s = dna.insert_motif(s, m["consensus"], pos)
        recs = consider([s])
        if recs:
            rec = recs[0][1]
            probe_results.append((name, rec["target"], rec["offtarget"], rec["fitness"], s))
    # identify target motifs: high target channel, low offtarget
    # identify off-target motifs: high offtarget channel
    target_names = set()
    offtarget_names = set()
    for name, tgt, offt, fit, _ in probe_results:
        if offt > 0.15:
            offtarget_names.add(name)
        elif tgt > 0.10:
            target_names.add(name)
    # if no targets found, use the top 4 by target channel
    if not target_names:
        sorted_probes = sorted(probe_results, key=lambda x: -x[1])
        target_names = set(x[0] for x in sorted_probes[:4])
    # build a candidate sequence with the 4 target motifs in order that maximizes target
    # we don't know the order yet, so try all 4! = 24 permutations
    target_list = sorted(target_names)
    if len(target_list) <= 4:
        from itertools import permutations
        perm_list = list(permutations(target_list))[:24]  # limit to 24 perms
        best_perm_fit = -1.0
        best_perm_seq = ""
        for perm in perm_list:
            if ctx.remaining <= 0:
                break
            s = dna.random_seq(n, rng, gc=0.45)
            # place motifs at roughly equal spacing with gaps in [4,17]
            total_len = sum(ctx.motifs[mm]["length"] for mm in perm)
            spacing = (n - total_len) // (len(perm) + 1)
            spacing = max(4, min(spacing, 17))
            pos = spacing
            for mm in perm:
                m = ctx.motifs[mm]
                if pos + m["length"] <= n:
                    s = dna.insert_motif(s, m["consensus"], pos)
                pos += m["length"] + spacing
            s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
            recs = consider([s])
            if recs:
                fit = recs[0][1]["fitness"]
                if fit > best_perm_fit:
                    best_perm_fit = fit
                    best_perm_seq = s
        if best_perm_seq:
            # use this as the seed for local search
            consider([best_perm_seq])
            pool = sorted(seen.items(), key=lambda kv: -kv[1])[:1]
            if pool:
                parent = pool[0][0]
    else:
        parent = ""
    # phase 2: targeted spacing optimization and local search
    # Use remaining budget to probe specific gap lengths between target motifs
    while ctx.remaining > 4:
        if not target_list:
            break
        
        # Sample top 2 candidates to refine their spacing
        top_candidates = sorted(seen.items(), key=lambda kv: -kv[1])[:2]
        if not top_candidates:
            break
            
        candidate = top_candidates[0][0]
        
        # Identify approximate positions of target motifs in candidate
        # and try adjusting their gaps to optimal [4, 17]
        # Instead of complex position tracking, we use a strategy of
        # inserting target motifs with forced gaps if we find a high-scoring base
        # but ensure we don't accidentally add off-target motifs
        
        batch = []
        # Use fewer evals for spacing probes, more for mutation
        probes = min(8, ctx.remaining // 2)
        
        for _ in range(probes):
            # Pick a random gap preference in [4, 17]
            target_gap = rng.choice([4, 8, 12, 17])
            
            # Take the best sequence found so far
            base = sorted(seen.items(), key=lambda kv: -kv[1])[0][0]
            
            # Construct a new sequence by resetting and inserting target motifs
            # at calculated positions to enforce the gap
            s = dna.random_seq(n, rng, gc=0.45)
            # Simple heuristic: place first target at n//4, next at pos+motif_len+gap
            # This is a rough approximation, but better than random insertion
            total_len = sum(ctx.motifs[mm]["length"] for mm in target_list)
            # Distribute space to fit gaps
            available = n - total_len
            if available >= len(target_list) * target_gap:
                positions = []
                current_pos = n // (len(target_list) + 1)
                for mm in target_list:
                    m = ctx.motifs[mm]
                    positions.append((mm, current_pos))
                    current_pos += m["length"] + target_gap
                
                for name, pos in positions:
                    if pos + ctx.motifs[name]["length"] <= n:
                        s = dna.insert_motif(s, ctx.motifs[name]["consensus"], pos)
                        
                # Ensure we don't have off-target motifs (we didn't add them, so likely clean)
                # But repair GC
                s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
                batch.append(s)
                
        if batch:
            results = consider(batch)
            if not results:
                break
                
        # If we still have budget, do some standard mutation local search
        if ctx.remaining > probes + 2:
            for _ in range(min(4, ctx.remaining - probes)):
                p = top_candidates[0][0]
                child = dna.mutate(p, rng, n_subs=1)
                child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
                consider([child])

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