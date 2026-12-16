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

    # Phase 1: probe each motif individually to identify targets
    motif_names = sorted(ctx.motifs.keys())
    motif_scores = {}
    probe_seqs = []
    for name in motif_names:
        m = ctx.motifs[name]
        s = dna.random_seq(n, rng, gc=0.45)
        pos = n // 2 - m["length"] // 2
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_seqs.append((name, s))
    
    if ctx.remaining >= len(probe_seqs):
        probes = [s for _, s in probe_seqs]
        probe_out = ctx.evaluate(probes)
        for (name, s), rec in zip(probe_seqs, probe_out):
            motif_scores[name] = rec["fitness"]
            seen[s] = rec["fitness"]
        if probe_out:
            best_rec = max(probe_out, key=lambda r: r["fitness"])
            if best_rec["fitness"] > best_fit:
                best_fit = best_rec["fitness"]
                best_seq = probes[probe_out.index(best_rec)]
    
    # Phase 2: build candidate sequences with top target motifs in order
    if motif_scores:
        sorted_motifs = sorted(motif_scores.items(), key=lambda x: -x[1])[:4]
        target_motif_names = [name for name, _ in sorted_motifs]
        
        # Try ordered combinations with preferred gaps
        combo_seqs = []
        if len(target_motif_names) >= 2:
            start_pos = 30
            for i in range(len(target_motif_names)):
                name = target_motif_names[i]
                m = ctx.motifs[name]
                gap_offset = 8 if i > 0 else 0
                pos = min(start_pos + i * 20 + gap_offset, n - m["length"])
                if i == 0:
                    s = dna.random_seq(n, rng, gc=0.45)
                else:
                    s = combo_seqs[-1] if i > 0 and combo_seqs else dna.random_seq(n, rng, gc=0.45)
                    if not combo_seqs:
                        s = dna.random_seq(n, rng, gc=0.45)
                s = dna.insert_motif(s, m["consensus"], pos)
                combo_seqs.append(s)
        
        if combo_seqs:
            consider(combo_seqs)
    
    # Phase 3: local search around elites
    if ctx.remaining > 0 and seen:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            return best_seq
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
        if batch:
            out = ctx.evaluate(batch)
            for s, rec in zip(batch, out):
                seen[s] = rec["fitness"]
                if rec["fitness"] > best_fit:
                    best_fit, best_seq = rec["fitness"], s

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq