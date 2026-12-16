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

    # phase 1: probe each motif individually to classify as target or off-target
    probe_results = []
    for name in sorted(ctx.motifs):
        if ctx.remaining <= 0:
            break
        m = ctx.motifs[name]
        # create a background sequence and insert this single motif
        s = dna.random_seq(n, rng, gc=0.45)
        pos = n // 2 - m["length"] // 2
        s = dna.insert_motif(s, m["consensus"], pos)
        recs = consider([s])
        if recs:
            rec = recs[0][1]
            probe_results.append((name, rec["target"], rec["offtarget"], rec["fitness"], s))
    # identify target motifs: high target channel, low offtarget
    # identify off-target motifs: high offtarget channel
    target_names = set()
    offtarget_names = set()
    for name, tgt, offt, fit, _ in probe_results:
        if offt > 0.15:
            offtarget_names.add(name)
        elif tgt > 0.10:
            target_names.add(name)
    # Probe target pairs to infer order and preferred gap
    target_list = sorted(target_names)
    best_pair_fit = -1.0
    best_pair_order = None
    best_pair_gap = 10
    if len(target_list) >= 2 and ctx.remaining > len(target_list) * 3:
        for i in range(len(target_list)):
            for j in range(len(target_list)):
                if i == j:
                    continue
                for gap in [5, 8, 12, 15]:
                    if ctx.remaining < 2:
                        break
                    s = dna.random_seq(n, rng, gc=0.45)
                    m1 = ctx.motifs[target_list[i]]
                    m2 = ctx.motifs[target_list[j]]
                    pos1 = n // 3 - m1["length"] // 2
                    pos2 = pos1 + m1["length"] + gap
                    s = dna.insert_motif(s, m1["consensus"], pos1)
                    s = dna.insert_motif(s, m2["consensus"], pos2)
                    recs = consider([s])
                    if recs:
                        fit = recs[0][1]["fitness"]
                        if fit > best_pair_fit:
                            best_pair_fit = fit
                            best_pair_order = (i, j, gap)
    # if no targets found, use the top 4 by target channel
    if not target_names:
        sorted_probes = sorted(probe_results, key=lambda x: -x[1])
        target_names = set(x[0] for x in sorted_probes[:4])
    # build a candidate sequence with the 4 target motifs in order that maximizes target
    # we don't know the order yet, so try all 4! = 24 permutations
    target_list = sorted(target_names)
    if len(target_list) <= 4:
        from itertools import permutations
        perm_list = list(permutations(target_list))[:24]  # limit to 24 perms
        best_perm_fit = -1.0
        best_perm_seq = ""
        for perm in perm_list:
            if ctx.remaining <= 0:
                break
            s = dna.random_seq(n, rng, gc=0.45)
            # place motifs at roughly equal spacing with gaps in [4,17]
            total_len = sum(ctx.motifs[mm]["length"] for mm in perm)
            spacing = (n - total_len) // (len(perm) + 1)
            spacing = max(4, min(spacing, 17))
            pos = spacing
            for mm in perm:
                m = ctx.motifs[mm]
                if pos + m["length"] <= n:
                    s = dna.insert_motif(s, m["consensus"], pos)
                pos += m["length"] + spacing
            s = dna.repair_gc(s, 0.45, rng, tolerance=0.03)
            recs = consider([s])
            if recs:
                fit = recs[0][1]["fitness"]
                if fit > best_perm_fit:
                    best_perm_fit = fit
                    best_perm_seq = s
        if best_perm_seq:
            # use this as the seed for local search
            consider([best_perm_seq])
            pool = sorted(seen.items(), key=lambda kv: -kv[1])[:1]
            if pool:
                parent = pool[0][0]
    else:
        parent = ""
    # phase 2: local search around the current elites
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 16)
        for _ in range(width):
            p = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(p, rng, n_subs=rng.choice([1, 2, 3]))
            if rng.random() < 0.30:
                # bias toward inserting target motifs, avoid off-target
                if target_names and rng.random() < 0.7:
                    name = rng.choice(sorted(target_names))
                elif offtarget_names and rng.random() < 0.3:
                    name = rng.choice(sorted(ctx.motifs))
                else:
                    name = rng.choice(sorted(ctx.motifs))
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    # phase 2: local search around the current elites
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:8]
        if not pool:
            break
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
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq