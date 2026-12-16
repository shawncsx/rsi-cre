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

    # Phase 1: probe motifs individually to infer assay signal
    # Create a base sequence and test each motif insertion
    base_seq = dna.random_seq(n, ctx.rng, gc=0.45)
    base_rec = ctx.evaluate([base_seq])
    seen[base_seq] = base_rec[0]["fitness"]
    base_fit = base_rec[0]["fitness"]
    
    motif_scores = {}
    for name, m in ctx.motifs.items():
        # Insert motif at a fixed position to test its effect
        probe_pos = n // 4  # consistent position for fair comparison
        probe_seq = dna.insert_motif(base_seq, m["consensus"], probe_pos)
        if probe_seq not in seen:
            probe_recs = ctx.evaluate([probe_seq])
            seen[probe_seq] = probe_recs[0]["fitness"]
            motif_scores[name] = probe_recs[0]["fitness"] - base_fit
    
    # Phase 2: guided local search using motif signals
    # Rank motifs by probe fitness impact; prefer positive ones, else top 2
    if motif_scores:
        ranked_motifs = sorted(motif_scores.items(), key=lambda x: -x[1])
        preferred_motifs = [name for name, score in ranked_motifs if score > 0]
        if len(preferred_motifs) < 2:
            preferred_motifs = [name for name, _ in ranked_motifs[:3]]
        
        # Identify motifs with high off-target penalties to avoid
        avoided_motifs = set()
        base_offtarget = base_rec[0].get("offtarget", 0.0)
        for name in preferred_motifs:
            probe_seq = dna.insert_motif(base_seq, ctx.motifs[name]["consensus"], n // 4)
            if probe_seq in seen:
                pass # already probed
            else:
                probe_recs = ctx.evaluate([probe_seq])
                seen[probe_seq] = probe_recs[0]["fitness"]
                offtarget = probe_recs[0].get("offtarget", 0.0)
                if offtarget > base_offtarget + 0.05:
                    avoided_motifs.add(name)
        
        # Filter preferred motifs to exclude high-off-target ones if possible
        filtered_preferred = [m for m in preferred_motifs if m not in avoided_motifs]
        if filtered_preferred:
            preferred_motifs = filtered_preferred
    else:
        preferred_motifs = list(ctx.motifs.keys())[:2]
    
    # Generate initial candidates with ordered motif insertion based on ranked motifs
    init = []
    n_init = min(32, max(16, ctx.budget // 4))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        # Insert top 1-2 motifs in ranked order with spacing
        k = min(2, len(preferred_motifs))
        insert_positions = sorted([rng.randrange(0, n - ctx.motifs[name]["length"]) for name in preferred_motifs[:k]])
        for name in preferred_motifs[:k]:
            m = ctx.motifs[name]
            pos = insert_positions[preferred_motifs.index(name)]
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
            if rng.random() < 0.25 and preferred_motifs:
                name = rng.choice(preferred_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq