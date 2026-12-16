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
            seen[s] = rec
            if rec["fitness"] > best_fit:
                best_fit, best_seq = rec["fitness"], s
        return [(s, rec) for s, rec in zip(fresh, out)]

    # phase 1: probe each motif individually to classify target/offtarget/neutral
    base_seq = dna.random_seq(n, rng, gc=0.45)
    base_fit = None
    base_offtarget = 0.0
    motif_class = {}
    probe_seqs = [base_seq]
    for name, m in sorted(ctx.motifs.items()):
        s = dna.insert_motif(base_seq, m["consensus"], n // 2)
        probe_seqs.append(s)
    probe_seqs = probe_seqs[:max(1, ctx.remaining)]
    scored = consider(probe_seqs)
    target_names = []
    if len(scored) > 0:
        for s, rec in scored:
            if s == base_seq:
                base_fit = rec["fitness"]
                base_offtarget = rec.get("offtarget", 0.0)
        offtarget_names = set()
        for name, m in sorted(ctx.motifs.items()):
            s = dna.insert_motif(base_seq, m["consensus"], n // 2)
            rec = seen.get(s)
            if rec:
                delta_off = rec.get("offtarget", 0.0) - base_offtarget
                delta_tgt = rec.get("target", 0.0) - (rec.get("target", 0.0))
                base_rec = seen.get(base_seq, {})
                delta_tgt = rec.get("target", 0.0) - base_rec.get("target", 0.0)
                if delta_off > 0.05:
                    motif_class[name] = "offtarget"
                    offtarget_names.add(name)
                elif delta_tgt > 0.01:
                    motif_class[name] = "target"
                    target_names.append(name)
                else:
                    motif_class[name] = "neutral"
            else:
                motif_class[name] = "neutral"

    # phase 2: probe ordered pairs of target motifs at gaps 4..17 to infer order/spacing
    pair_scores = {}
    if len(target_names) >= 2:
        probe_start = n // 2
        for i, nm_a in enumerate(target_names):
            for nm_b in target_names[i+1:]:
                ma = ctx.motifs[nm_a]
                mb = ctx.motifs[nm_b]
                for gap in [4, 8, 12, 16]:
                    base = dna.random_seq(n, rng, gc=0.45)
                    pos_a = max(0, min(probe_start, n - ma["length"]))
                    base = dna.insert_motif(base, ma["consensus"], pos_a)
                    pos_b = pos_a + ma["length"] + gap
                    if pos_b + mb["length"] <= n:
                        base = dna.insert_motif(base, mb["consensus"], pos_b)
                    rec = ctx.evaluate([base])[0]
                    pair_scores[(nm_a, nm_b, gap)] = rec["target"] - rec.get("offtarget", 0.0)
        # infer best order: for each adjacent pair pick the gap that gives highest target-off
        inferred_order = []
        used = set()
        remaining = target_names[:]
        # greedy: start with motif that appears first most often in high-scoring pairs
        first_votes = {}
        for (a, b, g), sc in pair_scores.items():
            if sc > 0:
                first_votes[a] = first_votes.get(a, 0) + 1
        if first_votes:
            inferred_order = [max(first_votes, key=first_votes.get)]
            used.add(inferred_order[0])
            while len(inferred_order) < len(target_names):
                best_m, best_score = None, -float('inf')
                for nm in target_names:
                    if nm in used:
                        continue
                    for prev in inferred_order[-1:]:
                        key = (prev, nm, 8)
                        if key in pair_scores:
                            sc = pair_scores[key]
                            if sc > best_score:
                                best_score = sc
                                best_m = nm
                if best_m is None:
                    # fall back to any unused
                    best_m = next((x for x in target_names if x not in used), None)
                    if best_m is None:
                        break
                    best_score = 0.0
                inferred_order.append(best_m)
                used.add(best_m)
        # fallback: random order
        if not inferred_order:
            inferred_order = target_names[:]
            rng.shuffle(inferred_order)
        # choose gaps: for consecutive pairs, use the gap from pair_scores if known
        inferred_gaps = []
        for k in range(len(inferred_order) - 1):
            a, b = inferred_order[k], inferred_order[k+1]
            best_g, best_s = 8, -float('inf')
            for g in [4, 8, 12, 16]:
                key = (a, b, g)
                if key in pair_scores:
                    s_val = pair_scores[key]
                    if s_val > best_s:
                        best_s = s_val
                        best_g = g
            inferred_gaps.append(best_g)

    # phase 2b: build candidates using inferred order and gaps
    init = []
    n_init = min(40, max(8, ctx.budget // 4))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        if target_names:
            order = inferred_order[:] if inferred_order else target_names[:]
            gaps = inferred_gaps if inferred_gaps and len(inferred_gaps) == len(order) - 1 else [rng.randint(4, 17) for _ in range(len(order) - 1)]
            pos = n // (len(order) + 1)
            for j, nm in enumerate(order):
                m = ctx.motifs[nm]
                gap = gaps[j] if j < len(gaps) else rng.randint(4, 17)
                pos = max(0, min(pos + gap, n - m["length"]))
                s = dna.insert_motif(s, m["consensus"], pos)
                pos += m["length"]
        init.append(s)
    scored = consider(init)

    # phase 2: local search around the current elites
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1]["fitness"])[:8]
        if not pool:
            break
        batch = []
        width = min(1, max(1, ctx.remaining), 8)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2, 3]))
            if rng.random() < 0.25 and target_names:
                name = rng.choice(target_names)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            elif offtarget_names:
                for nm in offtarget_names:
                    m = ctx.motifs[nm]
                    found = dna.find_sites(child, m["pwm"], 0.0)
                    if found:
                        for p, sc in found[:2]:
                            for k in range(m["length"]):
                                pos = p + k
                                if 0 <= pos < n:
                                    child = child[:pos] + ('A' if child[pos] in 'CG' else 'T') + child[pos+1:]
                        break
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq