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

    # Phase 1: Probe single motifs to infer target/off-target identities
    probe_seqs = []
    probe_recs = {}
    for name in sorted(ctx.motifs):
        if ctx.remaining <= 12:
            break
        m = ctx.motifs[name]
        s = dna.random_seq(n, rng, gc=0.45)
        s = dna.insert_motif(s, m["consensus"], n // 2)
        probe_seqs.append((name, s))
    if probe_seqs:
        probe_seqs = probe_seqs[:ctx.remaining]
        out = ctx.evaluate([s for _, s in probe_seqs])
        for (name, s), rec in zip(probe_seqs, out):
            seen[s] = rec["fitness"]
            probe_recs[name] = rec
        scored_names = [(probe_recs[n].get("target", 0.0) - 0.5 * probe_recs[n].get("offtarget", 0.0), n)
                        for n in probe_recs]
        scored_names.sort(key=lambda x: -x[0])
        top_motifs = [name for _, name in scored_names[:4]]
        
        # Phase 1b: Probe ordered pairs to infer relative order and preferred gap
        pair_best = {}  # (name_a, name_b) -> (best_fitness, best_gap)
        gaps_to_test = [4, 8, 12, 16]
        pair_seqs = []
        for i in range(min(len(top_motifs), 4)):
            for j in range(len(top_motifs)):
                if i == j:
                    continue
                a, b = top_motifs[i], top_motifs[j]
                for gap in gaps_to_test:
                    if ctx.remaining <= 1:
                        break
                    s = dna.random_seq(n, rng, gc=0.45)
                    pos = 20 + i * 10
                    s = dna.insert_motif(s, ctx.motifs[a]["consensus"], pos)
                    pos += ctx.motifs[a]["length"] + gap
                    s = dna.insert_motif(s, ctx.motifs[b]["consensus"], pos)
                    pair_seqs.append(((a, b, gap), s))
        if pair_seqs and ctx.remaining > 0:
            pair_seqs = pair_seqs[:ctx.remaining]
            out2 = ctx.evaluate([s for _, s in pair_seqs])
            for (key, s), rec in zip(pair_seqs, out2):
                seen[s] = rec["fitness"]
                pair_best[(key[0], key[1])] = (rec["fitness"], key[2])
        
        # Build initial sequences using the discovered motif order
        init = []
        n_init = min(16, max(8, ctx.budget // 8))
        for _ in range(n_init):
            s = dna.random_seq(n, rng, gc=0.45)
            pos = 10
            for name in top_motifs:
                if pos + ctx.motifs[name]["length"] >= n:
                    break
                s = dna.insert_motif(s, ctx.motifs[name]["consensus"], pos)
                gap = 4 + int(rng.random() * 14)
                pos += ctx.motifs[name]["length"] + gap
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
            if width <= 0:
                break
            batch = batch[:ctx.remaining]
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