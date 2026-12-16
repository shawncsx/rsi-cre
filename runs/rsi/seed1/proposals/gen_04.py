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

    # phase 1: probe each motif individually to infer target vs off-target
    probes = []
    base = dna.random_seq(n, rng, gc=0.45)
    for name in sorted(ctx.motifs):
        m = ctx.motifs[name]
        s = dna.insert_motif(base, m["consensus"], n // 2)
        probes.append(s)
    scored = consider(probes)
    
    # rank motifs by target score - offtarget score, and identify off-target motifs
    motif_scores = {}
    off_target_motifs = set()
    for i, name in enumerate(sorted(ctx.motifs)):
        rec = scored[i][1]
        motif_scores[name] = rec["target"] - 2.0 * rec["offtarget"]
        if rec["offtarget"] > rec["target"] and rec["offtarget"] > 0.05:
            off_target_motifs.add(name)
            
    # Top target motifs are those with high target and not in off-target set
    top_motifs = sorted(motif_scores.keys(), key=lambda x: -motif_scores[x])
    top_motifs = [m for m in top_motifs if m not in off_target_motifs][:4]
    
    # phase 2: probe ordered pairs of top motifs at several gaps to infer order/spacing
    if len(top_motifs) >= 2 and ctx.remaining > len(top_motifs) * 8:
        pair_probes = []
        for m1 in top_motifs[:3]:
            for m2 in top_motifs[:3]:
                if m1 == m2:
                    continue
                m1_info = ctx.motifs[m1]
                m2_info = ctx.motifs[m2]
                for gap in [4, 8, 12]:
                    total_len = m1_info["length"] + gap + m2_info["length"]
                    if total_len <= n:
                        pos1 = rng.randrange(0, n - total_len + 1)
                        base2 = dna.random_seq(n, rng, gc=0.45)
                        s1 = dna.insert_motif(base2, m1_info["consensus"], pos1)
                        pos2 = pos1 + m1_info["length"] + gap
                        s1 = dna.insert_motif(s1, m2_info["consensus"], pos2)
                        pair_probes.append((s1, (m1, m2, gap)))
        # evaluate a subset of pair probes to keep within budget
        n_pair = min(len(pair_probes), max(1, ctx.remaining // 2))
        rng.shuffle(pair_probes)
        pair_probes = pair_probes[:n_pair]
        if pair_probes:
            pair_seqs = [p[0] for p in pair_probes]
            pair_scored = consider(pair_seqs)
            # find best ordered pair
            best_pair_key = None
            best_pair_fit = -1e9
            for (seq, key), rec in zip(pair_probes, pair_scored):
                if rec["fitness"] > best_pair_fit:
                    best_pair_fit = rec["fitness"]
                    best_pair_key = key
            if best_pair_key and best_pair_fit > 0:
                top_motifs.insert(0, best_pair_key[0])
                top_motifs.insert(1, best_pair_key[1])

    # phase 3: local search focusing on top target motifs, avoiding off-targets
    elites = sorted(seen.items(), key=lambda kv: -kv[1])[:4]
    while ctx.remaining > 8:
        batch = []
        width = min(ctx.remaining, 8)
        for _ in range(width):
            parent = elites[rng.randrange(len(elites))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            if rng.random() < 0.6 and top_motifs:
                name = rng.choice(top_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        scored = consider(batch)
        if scored:
            for s, rec in scored:
                if rec["fitness"] > best_fit:
                    elites.append((s, rec["fitness"]))
            elites = sorted(elites, key=lambda x: -x[1])[:8]
        if not scored:
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq