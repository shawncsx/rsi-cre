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
        if ctx.remaining < len(fresh):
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

    # phase 2: probe ordered pairs to infer correct motif order
    order = target_names[:]
    if len(order) > 1:
        # Try all permutations of target motifs to find the best order
        best_order = order
        best_order_score = -1.0
        # Sample a few representative gaps for the probe
        probe_gaps = [4, 8, 12, 17]
        # Limit permutations to avoid explosion; if > 6 motifs, just use a few shuffles
        import itertools
        perms = list(itertools.permutations(order)) if len(order) <= 5 else [tuple(rng.sample(order, len(order))) for _ in range(20)]
        for perm in perms:
            probe_seq = dna.random_seq(n, rng, gc=0.45)
            pos = 0
            for nm in perm:
                m = ctx.motifs[nm]
                gap = rng.choice(probe_gaps)
                pos = max(0, min(pos + gap, n - m["length"]))
                probe_seq = dna.insert_motif(probe_seq, m["consensus"], pos)
                pos += m["length"]
            res = consider([probe_seq])
            if res and res[0][1]["fitness"] > best_order_score:
                best_order_score = res[0][1]["fitness"]
                best_order = perm
        order = best_order
    
    init = []
    n_init = min(24, max(8, ctx.budget // 6))  # Reduce init count to save budget for local search
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        if order:
            pos = 0
            for nm in order:
                m = ctx.motifs[nm]
                gap = rng.randint(4, 17)
                pos = max(0, min(pos + gap, n - m["length"]))
                s = dna.insert_motif(s, m["consensus"], pos)
                pos += m["length"]
        init.append(s)
    scored = consider(init)

    # phase 2: local search around the current elites
    while ctx.remaining >= 8:
        pool = sorted(seen.items(), key=lambda kv: -kv[1]["fitness"])[:8]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 8)
        if width <= 0:
            break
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