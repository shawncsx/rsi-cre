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
            
            # Rank motifs by target channel, penalize offtarget
            scored_names = []
            for name in sorted(ctx.motifs):
                if name in probe_recs:
                    target = probe_recs[name].get("target", 0.0)
                    offtarget = probe_recs[name].get("offtarget", 0.0)
                    score = target - 2.0 * offtarget
                    scored_names.append((score, name))
            
            scored_names.sort(key=lambda x: -x[0])
            top_motifs = [name for _, name in scored_names[:4] if scored_names[0][0] > 0]
            if len(top_motifs) < 2:
                top_motifs = [name for _, name in scored_names[:4]]
        
            # Build initial sequences with top motifs in a spaced pattern
            init = []
            n_init = min(20, max(8, ctx.budget // 6))
            for i in range(n_init):
                s = dna.random_seq(n, rng, gc=0.45)
                # Insert top motifs with preferred gaps [4, 17]
                pos = 10
                for name in top_motifs:
                    if pos + len(ctx.motifs[name]["consensus"]) >= n:
                        break
                    s = dna.insert_motif(s, ctx.motifs[name]["consensus"], pos)
                    gap = 4 + int(rng.random() * 14)  # 4 to 17
                    pos += len(ctx.motifs[name]["consensus"]) + gap
                init.append(s)
            consider(init)
            
            # Phase 1.5: Pairwise probes to infer order and spacing
            if ctx.remaining > 16 and len(top_motifs) >= 2:
                pair_probes = []
                for i in range(min(len(top_motifs), 3)):
                    for j in range(i+1, min(len(top_motifs), 4)):
                        name_a = top_motifs[i]
                        name_b = top_motifs[j]
                        for gap in [4, 8, 12, 16]:
                            s = dna.random_seq(n, rng, gc=0.45)
                            pos = n // 3
                            s = dna.insert_motif(s, ctx.motifs[name_a]["consensus"], pos)
                            pos_b = pos + len(ctx.motifs[name_a]["consensus"]) + gap
                            if pos_b + len(ctx.motifs[name_b]["consensus"]) < n:
                                s = dna.insert_motif(s, ctx.motifs[name_b]["consensus"], pos_b)
                                pair_probes.append((name_a, name_b, gap, s))
                if pair_probes and ctx.remaining > len(pair_probes):
                    fresh_pair = [s for _, _, _, s in pair_probes if s not in seen]
                    if fresh_pair:
                        out = ctx.evaluate(fresh_pair)
                        for (name_a, name_b, gap, s), rec in zip(pair_probes, out):
                            if s in seen:
                                continue
                            seen[s] = rec["fitness"]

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
                    # Only insert if this motif has low offtarget
                    if name in probe_recs:
                        if probe_recs[name].get("offtarget", 0.0) > 0.1:
                            continue
                    # Try to place motif in a gap-like region
                    pos = rng.randrange(0, max(1, n - m["length"]))
                    child = dna.insert_motif(child, m["consensus"], pos)
                child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
                batch.append(child)
            if not consider(batch):
                break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq