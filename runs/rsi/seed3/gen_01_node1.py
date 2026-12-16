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

    # phase 1: probe each motif individually to infer target/offtarget channels
    motif_names = sorted(ctx.motifs.keys())
    target_motifs = []
    offtarget_motifs = []
    
    # Use ~128//12 ≈ 10 slots for probing if we probe all 12, or fewer if budget is tight
    # We will create one sequence per motif, inserting it in a neutral background
    probe_seqs = []
    probe_map = {}
    for name in motif_names:
        m = ctx.motifs[name]
        # Create a neutral background
        bg = dna.random_seq(n, rng, gc=0.45)
        # Insert the motif in the middle
        pos = (n - m["length"]) // 2
        seq = dna.insert_motif(bg, m["consensus"], pos)
        probe_seqs.append(seq)
        probe_map[seq] = name
        
    # Evaluate probes
    probe_results = consider(probe_seqs)
    
    # Identify motifs based on target and offtarget scores
    # If a motif yields high target score, it's likely part of the target grammar.
    # If it yields high offtarget score, it's part of the off-target program.
    for s, rec in probe_results:
        name = probe_map.get(s)
        if name is None:
            continue
        if rec.get("target", 0) > 0.1: # Threshold for likely target
            target_motifs.append(name)
        elif rec.get("offtarget", 0) > 0.1: # Threshold for likely off-target
            offtarget_motifs.append(name)
            
    # If no motifs were identified as target, fallback to random selection or all
    if not target_motifs:
        target_motifs = motif_names[:4] # Just take first few as a guess
        ctx.log("No clear target motifs, using random selection")
        
    # Phase 1.5: Generate better candidates using identified target motifs
    init = []
    n_init = min(32, max(8, ctx.budget // 4))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        
        # Insert target motifs with random spacing to explore the grammar
        # We place them in distinct regions to maintain relative order somewhat
        if target_motifs:
            # Shuffle target motifs to explore order
            shuffled_motifs = target_motifs[:]
            rng.shuffle(shuffled_motifs)
            
            # Determine positions
            positions = [rng.randrange(0, n - ctx.motifs[name]["length"]) for name in shuffled_motifs]
            # Ensure some minimum distance between them if possible, though not strictly required
            for name in shuffled_motifs:
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                s = dna.insert_motif(s, m["consensus"], pos)
                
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