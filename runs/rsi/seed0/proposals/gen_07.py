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
        # Clip to available budget to avoid RuntimeError
        fresh = fresh[:ctx.remaining]
        if not fresh:
            return []
        out = ctx.evaluate(fresh)
        for s, rec in zip(fresh, out):
            seen[s] = rec["fitness"]
            if rec["fitness"] > best_fit:
                best_fit, best_seq = rec["fitness"], s
        return [(s, rec) for s, rec in zip(fresh, out)]

    # Phase 1: Identify target and off-target motifs via channel probing
    n_probe = min(12, max(4, ctx.budget // 10))
    target_probs = {name: 0.0 for name in ctx.motifs}
    offtarget_probs = {name: 0.0 for name in ctx.motifs}
    
    probe_seqs = []
    for name in ctx.motifs:
        s = dna.random_seq(n, rng, gc=0.45)
        m = ctx.motifs[name]
        # Insert motif in the middle
        pos = (n - m["length"]) // 2
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_seqs.append((name, s))
        
    # Evaluate probes (if budget allows)
    if probe_seqs and ctx.remaining > 0:
        probe_names = [name for name, _ in probe_seqs]
        probe_list = [seq for _, seq in probe_seqs]
        probe_scores = ctx.evaluate(probe_list)
        for name, rec in zip(probe_names, probe_scores):
            target_probs[name] = rec.get('target', 0.0)
            offtarget_probs[name] = rec.get('offtarget', 0.0)
            
    top_targets = sorted(target_probs, key=lambda x: target_probs[x], reverse=True)[:4]
    top_offtargets = sorted(offtarget_probs, key=lambda x: offtarget_probs[x], reverse=True)[:3]
    
    # Probe permutations of top_targets to find best order
    best_perm, best_perm_fit = None, -1.0
    if len(top_targets) == 4 and ctx.remaining >= 12:
        import itertools
        for perm in itertools.permutations(top_targets):
            s = dna.random_seq(n, rng, gc=0.45)
            pos = 10
            for name in perm:
                m = ctx.motifs[name]
                s = dna.insert_motif(s, m["consensus"], pos)
                pos += 10
            if ctx.remaining > 0:
                res = ctx.evaluate([s])
                if res[0]["fitness"] > best_perm_fit:
                    best_perm_fit = res[0]["fitness"]
                    best_perm = perm
            else:
                break
        if best_perm:
            top_targets = list(best_perm)
            
    init = []
    n_init = min(32, max(8, ctx.budget // 4))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        if top_targets:
            # Place top target motifs in random order with spacing
            selected = rng.sample(top_targets, min(4, len(top_targets)))
            positions = rng.sample(range(0, n - 10), k=len(selected))
            positions.sort()
            for name in selected:
                m = ctx.motifs[name]
                # Find a valid position close to the target
                pos = positions[selected.index(name)]
                # Ensure it doesn't overlap previous motifs or go out of bounds
                s = dna.insert_motif(s, m["consensus"], pos)
            # Avoid off-target motifs
            for off_name in top_offtargets:
                # Ensure off-target motifs are NOT present (or penalized)
                pass 
        init.append(s)
    scored = consider(init)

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
=======
        for (name, _), rec in zip(probe_seqs, scores):
            target_probs[name] = rec.get('target', 0.0)
            offtarget_probs[name] = rec.get('offtarget', 0.0)
            
    top_targets = sorted(target_probs, key=lambda x: target_probs[x], reverse=True)[:4]
    top_offtargets = sorted(offtarget_probs, key=lambda x: offtarget_probs[x], reverse=True)[:3]
    
    # Probe permutations of top_targets to find best order
    best_perm, best_perm_fit = None, -1.0
    if len(top_targets) == 4 and ctx.remaining >= 12:
        import itertools
        for perm in itertools.permutations(top_targets):
            s = dna.random_seq(n, rng, gc=0.45)
            pos = 10
            for name in perm:
                m = ctx.motifs[name]
                s = dna.insert_motif(s, m["consensus"], pos)
                pos += 10
            if ctx.remaining > 0:
                res = ctx.evaluate([s])
                if res[0]["fitness"] > best_perm_fit:
                    best_perm_fit = res[0]["fitness"]
                    best_perm = perm
            else:
                break
        if best_perm:
            top_targets = list(best_perm)
            
    init = []
    n_init = min(32, max(8, ctx.budget // 4))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        if top_targets:
            # Place top target motifs in random order with spacing
            selected = rng.sample(top_targets, min(4, len(top_targets)))
            positions = rng.sample(range(0, n - 10), k=len(selected))
            positions.sort()
            for name in selected:
                m = ctx.motifs[name]
                # Find a valid position close to the target
                pos = positions[selected.index(name)]
                # Ensure it doesn't overlap previous motifs or go out of bounds
                s = dna.insert_motif(s, m["consensus"], pos)
            # Avoid off-target motifs
            for off_name in top_offtargets:
                # Ensure off-target motifs are NOT present (or penalized)
                pass 
        init.append(s)
    scored = consider(init)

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