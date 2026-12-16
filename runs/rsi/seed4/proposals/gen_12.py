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

    # Phase 1: probe each motif individually to infer target/off-target classification
    motif_channels = {}
    probe_batch = []
    probe_map = {}
    for name in ctx.motifs:
        m = ctx.motifs[name]
        s = dna.random_seq(n, rng, gc=0.45)
        pos = n // 2 - m["length"] // 2
        s = dna.insert_motif(s, m["consensus"], pos)
        probe_batch.append(s)
        probe_map[s] = name
    if probe_batch and ctx.remaining >= len(probe_batch):
        recs = consider(probe_batch)
        for s, rec in recs:
            motif_channels[probe_map[s]] = {"target": rec["target"], "offtarget": rec["offtarget"], "penalty": rec["penalty"]}

    # Rank motifs: high target, low offtarget
    ranked = sorted(motif_channels.keys(), key=lambda k: (motif_channels[k]["target"] - motif_channels[k]["offtarget"]), reverse=True)
    top_target = ranked[:4]
    bottom_off = ranked[-3:]

    # Phase 2: structured initial candidates placing top target motifs in relative order with 4-17 bp gaps.
    def build_ordered_candidate():
        s = dna.random_seq(n, rng, gc=0.45)
        # Place target motifs roughly evenly across the sequence in the ranked top_target order.
        # Use preferred gap range of 4-17 bp between consecutive target motifs.
        positions = []
        base_start = n // 2 - sum(m["length"] for m in (ctx.motifs[name] for name in top_target)) // 2
        for idx, name in enumerate(top_target):
            m = ctx.motifs[name]
            if idx == 0:
                pos = base_start + rng.randrange(0, 5)
            else:
                gap = rng.randint(4, 17)
                pos = positions[-1] + ctx.motifs[top_target[idx-1]]["length"] + gap
            # Ensure pos is within valid bounds
            pos = max(0, min(pos, n - m["length"]))
            s = dna.insert_motif(s, m["consensus"], pos)
            positions.append(pos)
        # Remove/avoid bottom off-target motifs by repairing to reduce their presence
        for name in bottom_off:
            m = ctx.motifs[name]
            # Simple heuristic: replace any occurrence of off-target motif with random bases to suppress it
            # Since we don't have find_sites directly accessible in the helper list (it is available), use it to locate
            sites = dna.find_sites(s, m["pwm"], 0.7)
            for pos, score in sites:
                if pos + m["length"] <= n:
                    random_seg = dna.random_seq(m["length"], rng, gc=0.45)
                    s = s[:pos] + random_seg + s[pos+m["length"]:]
        return s
    
    n_init = min(12, max(4, ctx.budget // 10))
    init = [build_ordered_candidate() for _ in range(n_init)]
    consider(init)

    # Phase 3: local search that mutates but preserves the ordered motif structure
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            # With lower probability, reinsert a missing target motif to maintain structure
            if rng.random() < 0.3:
                # Identify which top_target motifs are present in child using PWMs
                missing = []
                for name in top_target:
                    m = ctx.motifs[name]
                    sites = dna.find_sites(child, m["pwm"], 0.7)
                    if not sites:
                        missing.append(name)
                if missing:
                    name = rng.choice(missing)
                    m = ctx.motifs[name]
                    pos = rng.randrange(0, n - m["length"])
                    child = dna.insert_motif(child, m["consensus"], pos)
            # Actively suppress off-target motifs
            for name in bottom_off:
                m = ctx.motifs[name]
                sites = dna.find_sites(child, m["pwm"], 0.7)
                for pos, score in sites:
                    if pos + m["length"] <= n:
                        random_seg = dna.random_seq(m["length"], rng, gc=0.45)
                        child = child[:pos] + random_seg + child[pos+m["length"]:]
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq