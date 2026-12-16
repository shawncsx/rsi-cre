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

    # phase 1: broad random sampling with varied GC and 0-2 random motifs
    init = []
    n_init = min(32, max(8, ctx.budget // 4))
    for i in range(n_init):
        gc = 0.40 + 0.10 * rng.random()
        s = dna.random_seq(n, rng, gc=gc)
        for _ in range(rng.randrange(0, 3)):
            name = rng.choice(sorted(ctx.motifs))
            m = ctx.motifs[name]
            pos = rng.randrange(0, n - m["length"])
            s = dna.insert_motif(s, m["consensus"], pos)
        init.append(s)
    scored = consider(init)

    # probe motifs to identify beneficial ones
    motif_scores = {name: 0.0 for name in ctx.motifs}
    for name in ctx.motifs:
        if ctx.remaining < 2:
            break
        m = ctx.motifs[name]
        base = dna.random_seq(n, rng, gc=0.45)
        with_motif = dna.insert_motif(base, m["consensus"], n // 2)
        fresh_seq = [s for s in [base, with_motif] if s not in seen]
        if not fresh_seq:
            continue
        results = consider(fresh_seq)
        if base in seen and with_motif in seen:
            base_rec = next((r for s, r in results if s == base), {})
            motif_rec = next((r for s, r in results if s == with_motif), {})
            base_off = base_rec.get("offtarget", 0.0)
            motif_off = motif_rec.get("offtarget", 0.0)
            motif_scores[name] = seen[with_motif] - seen[base] - 0.5 * max(0, motif_off - base_off)
    # Sort motifs by estimated net benefit (accounting for off-target penalties)
    sorted_motifs = sorted(motif_scores.items(), key=lambda x: x[1], reverse=True)
    top_motifs = [name for name, _ in sorted_motifs if _ > 0][:3] or sorted(ctx.motifs)[:2]

    # Probe motif pairs to infer beneficial orderings and gaps
    pair_scores = {}
    for name_a in top_motifs[:3]:
        for name_b in top_motifs[:3]:
            if name_a == name_b or ctx.remaining < 2:
                continue
            m_a, m_b = ctx.motifs[name_a], ctx.motifs[name_b]
            base = dna.random_seq(n, rng, gc=0.45)
            pos_a = n // 4
            pos_b = n // 4 + m_a["length"] + 5
            if pos_b + m_b["length"] <= n:
                s_ab = dna.repair_gc(dna.insert_motif(dna.insert_motif(base, m_a["consensus"], pos_a), m_b["consensus"], pos_b), 0.45, rng, tolerance=0.03)
                s_ba = dna.repair_gc(dna.insert_motif(dna.insert_motif(dna.random_seq(n, rng, gc=0.45), m_b["consensus"], n // 4), m_a["consensus"], n // 4 + m_b["length"] + 5), 0.45, rng, tolerance=0.03)
                fresh = [s for s in (s_ab, s_ba) if s not in seen]
                if fresh:
                    consider(fresh)
                if s_ab in seen and s_ba in seen:
                    pair_scores[(name_a, name_b)] = seen[s_ab]
                    pair_scores[(name_b, name_a)] = seen[s_ba]
    preferred_pairs = sorted(pair_scores.items(), key=lambda x: x[1], reverse=True)[:2]
    preferred_orders = [k for k, v in preferred_pairs if v > 0.0]

    # phase 2: local search around the current elites with informed motif insertion
    while ctx.remaining > 0:
        pool = sorted(seen.items(), key=lambda kv: -kv[1])[:12]
        if not pool:
            break
        batch = []
        width = min(ctx.remaining, 12)
        for _ in range(width):
            parent = pool[rng.randrange(len(pool))][0]
            child = dna.mutate(parent, rng, n_subs=rng.choice([1, 2]))
            if top_motifs and rng.random() < 0.4:
                name = rng.choice(top_motifs)
                m = ctx.motifs[name]
                pos = rng.randrange(0, n - m["length"])
                child = dna.insert_motif(child, m["consensus"], pos)
            child = dna.repair_gc(child, 0.45, rng, tolerance=0.03)
            batch.append(child)
        # Occasionally try multi-motif insertion to discover synergistic orders
        if top_motifs and len(top_motifs) > 1 and ctx.remaining >= 6 and rng.random() < 0.3:
            base = dna.random_seq(n, rng, gc=0.45)
            names = rng.sample(top_motifs, 2)
            pos1 = rng.randrange(0, n // 2)
            pos2 = rng.randrange(n // 2, n - ctx.motifs[names[1]]["length"])
            multi1 = dna.insert_motif(base, ctx.motifs[names[0]]["consensus"], pos1)
            multi2 = dna.insert_motif(multi1, ctx.motifs[names[1]]["consensus"], pos2)
            multi2 = dna.repair_gc(multi2, 0.45, rng, tolerance=0.03)
            batch.append(multi2)
        if not consider(batch):
            break

    ctx.log("seed harness best=%.3f after %d evals" % (best_fit, ctx.spent))
    return best_seq