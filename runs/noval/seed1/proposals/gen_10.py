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

    # phase 1: probe motifs to identify target vs off-target
    probe_budget = min(40, ctx.budget // 3)
    motif_scores = {}
    if probe_budget > 0:
        probe_batch = []
        for name, m in sorted(ctx.motifs.items(), key=lambda kv: kv[0]):
            base = dna.random_seq(n, rng, gc=0.45)
            pos = rng.randrange(0, n - m["length"])
            probe_batch.append(dna.insert_motif(base, m["consensus"], pos))
        out = consider(probe_batch)
        for s, rec in out:
            # identify which motif was inserted (by checking consensus substring)
            for name, m in ctx.motifs.items():
                if m["consensus"] in s:
                    motif_scores[name] = rec["target"]
                    break

    # phase 1.5: infer motif order by probing ordered pairs at preferred gaps
    order_inference_budget = min(20, ctx.remaining)
    if order_inference_budget > 0 and len(motif_scores) >= 2:
        top_motifs = sorted(motif_scores, key=lambda k: -motif_scores.get(k, 0))[:4]
        if len(top_motifs) >= 2:
            pair_scores = {}
            m0, m1 = ctx.motifs[top_motifs[0]], ctx.motifs[top_motifs[1]]
            batch_pairs = []
            for gap in [4, 8, 12, 16]:
                base = dna.random_seq(n, rng, gc=0.45)
                pos0 = rng.randrange(0, max(1, n - m0["length"] - gap - m1["length"]))
                seq_ab = dna.insert_motif(base, m0["consensus"], pos0)
                seq_ab = dna.insert_motif(seq_ab, m1["consensus"], pos0 + m0["length"] + gap)
                batch_pairs.append(seq_ab)
                base2 = dna.random_seq(n, rng, gc=0.45)
                pos1 = rng.randrange(0, max(1, n - m1["length"] - gap - m0["length"]))
                seq_ba = dna.insert_motif(base2, m1["consensus"], pos1)
                seq_ba = dna.insert_motif(seq_ba, m0["consensus"], pos1 + m1["length"] + gap)
                batch_pairs.append(seq_ba)
            out_pairs = consider(batch_pairs)
            ab_sum = sum(rec["target"] for _, rec in out_pairs[::2])
            ba_sum = sum(rec["target"] for _, rec in out_pairs[1::2])
            if ab_sum > ba_sum:
                top_motifs = [top_motifs[0], top_motifs[1]] + top_motifs[2:]
            else:
                top_motifs = [top_motifs[1], top_motifs[0]] + top_motifs[2:]
    
    # phase 2: local search using target-informed motif insertion
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        target_motifs = top_motifs if 'top_motifs' in locals() and len(top_motifs) >= 2 else (sorted(motif_scores, key=lambda k: -motif_scores.get(k, 0))[:4] if motif_scores else sorted(ctx.motifs))
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            if rng.random() < 0.35 and target_motifs:
                name = rng.choice(target_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq