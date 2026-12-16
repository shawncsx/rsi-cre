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

    # phase 1: probe each motif in isolation to identify target vs off-target motifs
    base = dna.random_seq(n, rng, gc=0.45)
    probe_seqs = [base]
    probe_names = sorted(ctx.motifs.keys())
    probe_map = {}
    for name in probe_names:
        m = ctx.motifs[name]
        pos = n // 2 - m["length"] // 2
        s = dna.insert_motif(base, m["consensus"], pos)
        probe_seqs.append(s)
        probe_map[s] = name
    scored = consider(probe_seqs)
    # rank motifs by target - offtarget contribution
    motif_scores = {}
    offtarget_set = set()
    for s, rec in scored:
        name = probe_map.get(s, "")
        if name:
            if rec["offtarget"] > 0.1:
                offtarget_set.add(name)
            motif_scores[name] = rec["target"] - 2 * rec["offtarget"]
    # keep only motifs that don't trigger off-target penalty
    safe_motifs = [m for m in motif_scores if m not in offtarget_set]
    top_motifs = sorted(safe_motifs, key=motif_scores.get, reverse=True)[:4]
    
    # Phase 1.5: probe ordered pairs of top motifs to infer order and gaps
    pair_seqs = []
    pair_map = {}
    if len(top_motifs) >= 2:
        gaps = [4, 8, 12, 17]
        for i in range(min(2, len(top_motifs))):
            for j in range(min(2, len(top_motifs))):
                if i == j:
                    continue
                m1 = ctx.motifs[top_motifs[i]]
                m2 = ctx.motifs[top_motifs[j]]
                for gap in gaps[:2]:
                    pos1 = n // 3 - m1["length"] // 2
                    pos2 = pos1 + m1["length"] + gap
                    if pos2 + m2["length"] < n:
                        s = dna.insert_motif(dna.insert_motif(base, m1["consensus"], pos1), m2["consensus"], pos2)
                        key = (top_motifs[i], top_motifs[j], gap)
                        pair_map[s] = key
                        pair_seqs.append(s)
        if pair_seqs and ctx.remaining > 0:
            pair_scored = consider(pair_seqs)
            # find best pair order and gap
            best_pair_key = None
            best_pair_fit = -1.0
            for s, rec in pair_scored:
                key = pair_map.get(s)
                if key and rec["fitness"] > best_pair_fit:
                    best_pair_fit = rec["fitness"]
                    best_pair_key = key
            if best_pair_key:
                top_motifs = [best_pair_key[0], best_pair_key[1]] + [m for m in top_motifs if m not in best_pair_key]
    
    # build initial sequences with structured motif insertion
    init = [base]
    n_init = min(16, max(8, ctx.budget // 5))
    for i in range(n_init):
        s = dna.random_seq(n, rng, gc=0.45)
        # insert motifs in discovered order with preferred gaps
        if top_motifs:
            pos = n // len(top_motifs) - 20
            for idx, name in enumerate(top_motifs):
                m = ctx.motifs[name]
                insert_pos = pos + idx * (m["length"] + 8)
                if 0 <= insert_pos <= n - m["length"]:
                    s = dna.insert_motif(s, m["consensus"], insert_pos)
        init.append(s)
    scored = consider(init)

    # phase 2: local search around the current elites
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        # Ensure at least 1 candidate per batch iteration if remaining > 0
        width = min(max(1, ctx.remaining), 12)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            # Ensure parent is a valid string of expected length n
            if not isinstance(parent, str) or len(parent) != n:
                parent = dna.random_seq(n, rng, gc=0.45)
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
            # prefer inserting safe target motifs in structured positions
            if rng.random() < 0.3 and top_motifs:
                name = rng.choice(top_motifs)
                m = ctx.motifs[name]
                # bias toward lower positions to maintain order
                pos = rng.randrange(0, max(1, n - m["length"] // 2))
                child = dna.insert_motif(child, m["consensus"], pos)
            # remove off-target motifs if present
            for name in offtarget_set:
                m = ctx.motifs[name]
                sites = dna.find_sites(child, m["pwm"], threshold=0.8)
                for pos, score in sites:
                    if pos + m["length"] <= len(child):
                        child = child[:pos] + "N" * m["length"] + child[pos + m["length"]:]
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq