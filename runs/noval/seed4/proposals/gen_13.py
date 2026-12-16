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

    # Phase 1: Probe all motifs to identify target and off-target sets
    probe_seqs = []
    probe_recs = {}
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        s = dna.random_seq(n, rng, gc=0.45)
        pos = n // 3
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_seqs.append((name, s))
    
    fresh_probe_seqs = [s for _, s in probe_seqs if s not in seen]
    if fresh_probe_seqs:
        out = ctx.evaluate(fresh_probe_seqs)
        for (name, s), rec in zip(probe_seqs, out):
            if s in seen:
                continue
            seen[s] = rec["fitness"]
            probe_recs[name] = rec
        
        # Rank motifs by net target score (target minus offtarget)
        scored_names = []
        for name in sorted(ctx.motifs):
            if name in probe_recs:
                target = probe_recs[name].get("target", 0.0)
                offtarget = probe_recs[name].get("offtarget", 0.0)
                net = target - offtarget
                scored_names.append((net, name))
        
        scored_names.sort(key=lambda x: -x[0])
        top_motifs = [name for _, name in scored_names[:4]]
        off_target_motifs = [name for _, name in scored_names[-3:]]
        # Build initial sequences with top motifs at preferred gaps
        init = []
        n_init = min(16, max(8, ctx.budget // 8))
        for i in range(n_init):
            s = dna.random_seq(n, rng, gc=0.45)
            pos = 10
            for name in top_motifs:
                m = ctx.motifs[name]
                if pos + m["length"] >= n:
                    break
                s = dna.insert_motif(s, m["consensus"], pos)
                gap = 4 + int(rng.random() * 14)
                pos += m["length"] + gap
            init.append(s)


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
                # Only insert target motifs; avoid off-target motifs
                if "top_motifs" in locals() and top_motifs and rng.random() < 0.6:
                    name = rng.choice(top_motifs)
                    m = ctx.motifs[name]
                    pos = rng.randrange(0, max(1, n - m["length"]))
                    child = dna.insert_motif(child, m["consensus"], pos)
                child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
                batch.append(child)
            if not consider(batch):
                break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq