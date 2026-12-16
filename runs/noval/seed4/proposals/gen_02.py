"""Seed harness: an uninformed baseline that a human would plausibly write
before looking at any assay data.

It samples random sequences with a controlled GC content, sprinkles one random
motif into a subset of them, and then runs a short mutation-based local search
around the best candidates.  It never uses motif order, spacing, or the
off-target channel, which is exactly the structure the RSI loop has to discover.
"""

import dna
import itertools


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
    
    fresh_probe_seqs = [s for _, s in probe_seqs if s not in seen]
    if probe_seqs and ctx.remaining > len(fresh_probe_seqs):
        # Evaluate all probes in one batch
        if fresh_probe_seqs and ctx.remaining >= len(fresh_probe_seqs):
            out = ctx.evaluate(fresh_probe_seqs)
            for s, rec in zip(fresh_probe_seqs, out):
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
            
            # Probe pairwise order and gaps to infer best arrangement
            best_combo = None
            best_combo_fit = -1.0
            gaps_to_test = [4, 8, 12, 17]
            pairs = list(itertools.permutations(top_motifs, 2))
            for a, b in pairs:
                for gap in gaps_to_test:
                    if ctx.remaining <= len(pairs) * len(gaps_to_test) + 10:
                        break
                    s = dna.random_seq(n, rng, gc=0.45)
                    pos_a = rng.randint(50, 100)
                    pos_b = pos_a + len(ctx.motifs[a]["consensus"]) + gap
                    if pos_b + len(ctx.motifs[b]["consensus"]) >= n:
                        continue
                    s = dna.insert_motif(s, ctx.motifs[a]["consensus"], pos_a)
                    s = dna.insert_motif(s, ctx.motifs[b]["consensus"], pos_b)
                    if s not in seen:
                        out = ctx.evaluate([s])
                        seen[s] = out[0]["fitness"]
                        if out[0]["fitness"] > best_combo_fit:
                            best_combo_fit = out[0]["fitness"]
                            best_combo = (a, b, gap, pos_a)
            
            # Build initial sequences based on inferred combo
            init = []
            n_init = min(16, max(8, ctx.budget // 8))
            for i in range(n_init):
                s = dna.random_seq(n, rng, gc=0.45)
                if best_combo:
                    a, b, gap, pos_a = best_combo
                    s = dna.insert_motif(s, ctx.motifs[a]["consensus"], pos_a)
                    pos_b = pos_a + len(ctx.motifs[a]["consensus"]) + gap
                    if pos_b + len(ctx.motifs[b]["consensus"]) < n:
                        s = dna.insert_motif(s, ctx.motifs[b]["consensus"], pos_b)
                    # Insert remaining top motifs with random spacing
                    for name in top_motifs:
                        if name not in (a, b):
                            pos = rng.randint(10, n - 20)
                            s = dna.insert_motif(s, ctx.motifs[name]["consensus"], pos)
                else:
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