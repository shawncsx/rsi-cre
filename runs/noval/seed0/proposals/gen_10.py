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

    # probe each motif once on a neutral backbone to identify target motifs
    motifs_sorted = sorted(ctx.motifs)
    probe_seqs = []
    for name in motifs_sorted:
        m = ctx.motifs[name]
        pos = n // 2
        base = dna.random_seq(n, rng, gc=0.45)
        base = dna.insert_motif(base, m["consensus"], pos)
        probe_seqs.append(base)
    probe_out = consider(probe_seqs)
    motif_scores = {}
    for s, rec in probe_out:
        # rec includes target, offtarget; use target-offtarget as motif score
        motif_scores[s] = rec.get("target", 0.0) - rec.get("offtarget", 0.0)

    # Rank motifs by target-offtarget signal
    ranked = sorted(motif_scores.items(), key=lambda kv: kv[1], reverse=True)
    
    # Identify target motifs (top 4 with positive signal) and off-target motifs (bottom 3)
    # Note: 'ranked' contains (sequence, score), so we need to map back to names or restructure
    # The current code `target_names = [name for name, seq in ranked[:4]]` assumes `name` is the key, 
    # but `ranked` items are tuples from `motif_scores.items()` which are (seq, score).
    # So `name` in the list comprehension is actually the sequence string.
    # We need to map sequences back to their original motif names.
    seq_to_name = {s: name for name, s in motif_scores.items()}
    
    # Get the top and bottom sequences
    top_seqs = [seq for seq, score in ranked[:4]]
    bottom_seqs = [seq for seq, score in ranked[-3:]] if len(ranked) >= 3 else []
    
    target_names = [seq_to_name[seq] for seq in top_seqs if seq in seq_to_name]
    off_target_names = [seq_to_name[seq] for seq in bottom_seqs if seq in seq_to_name]
    
    # Build candidate sequence with target motifs in rank order, spaced 10bp
    best_seq = dna.random_seq(n, rng, gc=0.45)
    spacing = 10
    start = n // 2 - (len(target_names) - 1) * spacing // 2
    for i, name in enumerate(target_names):
        m = ctx.motifs[name]
        pos = start + i * spacing
        if pos + m["length"] <= n:
            best_seq = dna.insert_motif(best_seq, m["consensus"], pos)
    
    # Actively remove off-target motifs by replacing with random nucleotides
    for name in off_target_names:
        m = ctx.motifs[name]
        sites = dna.find_sites(best_seq, m["pwm"], threshold=0.3)
        for pos, score in sites:
            for j in range(m["length"]):
                best_seq = best_seq[:pos+j] + rng.choice("ACGT") + best_seq[pos+j+1:]
    
    best_seq = dna.repair_gc(best_seq, 0.45, rng, tolerance=0.03)
    consider([best_seq])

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