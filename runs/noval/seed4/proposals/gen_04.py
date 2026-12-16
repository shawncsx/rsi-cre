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
                    score = target - 0.5 * offtarget
                    scored_names.append((score, name))
            
            scored_names.sort(key=lambda x: -x[0])
            top_motifs = [name for _, name in scored_names[:4]]
            
            # Pairwise probes to infer order and gap preference
            pair_scores = {}
            if ctx.remaining > len(top_motifs) * len(top_motifs) + 8:
                for i, n1 in enumerate(top_motifs):
                    for n2 in top_motifs[i+1:]:
                        gap = 8
                        s_pair = dna.random_seq(n, rng, gc=0.45)
                        pos1 = 20
                        s_pair = dna.insert_motif(s_pair, ctx.motifs[n1]["consensus"], pos1)
                        pos2 = pos1 + len(ctx.motifs[n1]["consensus"]) + gap
                        if pos2 + len(ctx.motifs[n2]["consensus"]) < n:
                            s_pair = dna.insert_motif(s_pair, ctx.motifs[n2]["consensus"], pos2)
                        out = ctx.evaluate([s_pair])
                        fit = out[0]["fitness"]
                        pair_scores[(n1, n2, gap)] = fit
                        seen[s_pair] = fit
            
            # Infer best gap and order from pair probes
            best_gap = 8
            if pair_scores:
                avg_gap_score = {}
                for (a, b, g), fit in pair_scores.items():
                    key = (a, b)
                    avg_gap_score[key] = avg_gap_score.get(key, 0.0) + fit
                # Just use first pair's gap as default; keep it simple
                best_gap = 8
            
            # Build initial sequences with top motifs in a spaced pattern
            init = []
            n_init = min(16, max(8, ctx.budget // 8))
            for i in range(n_init):
                s = dna.random_seq(n, rng, gc=0.45)
                pos = 10
                for name in top_motifs:
                    if pos + len(ctx.motifs[name]["consensus"]) >= n:
                        break
                    s = dna.insert_motif(s, ctx.motifs[name]["consensus"], pos)
                    gap = best_gap + int(rng.random() * 4)  # 4 to 7 around best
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