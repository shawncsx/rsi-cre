# -*- coding: utf-8 -*-
"""汇总温度 0.35 消融（新反馈 + 任务规格 + T=0.35，仅 rsi 条件）。

用法：
    python -m analysis.ablation_t035

读取 runs_ablate_t035/rsi/seed*/summary.json 与 events.jsonl，
写入 analysis/out/ablation_t035.txt 与 ablation_t035_seeds.csv。
"""
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs_ablate_t035" / "rsi"
OUT = ROOT / "analysis" / "out"
OUT.mkdir(parents=True, exist_ok=True)


def _betacf(a, b, x):
    maxit, eps, fpmin = 200, 3e-12, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = fpmin if abs(d) < fpmin else d
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = fpmin if abs(d) < fpmin else d
        c = 1.0 + aa / c
        c = fpmin if abs(c) < fpmin else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = fpmin if abs(d) < fpmin else d
        c = 1.0 + aa / c
        c = fpmin if abs(c) < fpmin else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_one_sided_p(t_stat, df):
    if t_stat <= 0:
        return 0.5
    return 0.5 * _betai(df / 2.0, 0.5, df / (df + t_stat * t_stat))


def _sign_test_p(n_above, n):
    return sum(math.comb(n, k) for k in range(n_above, n + 1)) / (2 ** n)


def load_base():
    s = json.loads((ROOT / "runs" / "seed" / "seed0" / "summary.json").read_text(encoding="utf-8"))
    return s["test_best"], s["probe32_best"]


def main():
    base_test, base_probe = load_base()
    rows = []
    statuses = Counter()
    errors = []
    for d in sorted(RUNS.glob("seed*")):
        sp = d / "summary.json"
        if not sp.exists():
            continue
        s = json.loads(sp.read_text(encoding="utf-8"))
        val_gain = s["best_val"] - s["seed_val"]
        test_gain = s["test_best"] - s["test_seed"]
        rows.append({
            "seed": d.name.replace("seed", ""),
            "best_val": s["best_val"],
            "test_best": s["test_best"],
            "probe32_best": s["probe32_best"],
            "val_gain": val_gain,
            "test_gain": test_gain,
            "accepted": s["n_accepted"],
            "failed": s["n_failed"],
            "best_gen": s["best_gen"],
        })
        evp = d / "events.jsonl"
        if evp.exists():
            for line in evp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                e = json.loads(line)
                if e.get("type") != "proposal":
                    continue
                statuses[e.get("status", "?")] += 1
                if e.get("status") == "error":
                    err = (e.get("error") or "").strip().splitlines()
                    errors.append(err[-1] if err else "unknown")

    tests = np.array([r["test_best"] for r in rows])
    probes = np.array([r["probe32_best"] for r in rows])
    val_gains = np.array([r["val_gain"] for r in rows])
    test_gains = np.array([r["test_gain"] for r in rows])
    n = len(rows)
    n_above = int(np.sum(tests > base_test))
    n_above_probe = int(np.sum(probes > base_probe))
    sign_p = _sign_test_p(n_above, n)
    t_stat = (tests.mean() - base_test) / (tests.std(ddof=1) / math.sqrt(n))
    t_p = _t_one_sided_p(t_stat, n - 1)
    tp_stat = (probes.mean() - base_probe) / (probes.std(ddof=1) / math.sqrt(n))
    tp_p = _t_one_sided_p(tp_stat, n - 1)

    lines = []
    lines.append("Ablation: rsi, agnes-3.0-flash, T=0.35, new per-env feedback + task spec")
    lines.append(f"baseline: test={base_test:.4f}, probe32={base_probe:.4f}")
    lines.append("")
    lines.append("seed  val     test    probe   val_gain test_gain acc fail best_gen")
    for r in rows:
        lines.append(
            f"{r['seed']:>4}  {r['best_val']:.4f}  {r['test_best']:.4f}  {r['probe32_best']:.4f}  "
            f"{r['val_gain']:+.4f}  {r['test_gain']:+.4f}   {r['accepted']}   {r['failed']}    {r['best_gen']}"
        )
    lines.append("")
    lines.append(
        f"test:  mean={tests.mean():.4f} std={tests.std(ddof=1):.4f} "
        f"min={tests.min():.4f} max={tests.max():.4f} above={n_above}/{n} "
        f"delta={tests.mean() - base_test:+.4f} sign_p={sign_p:.4f} "
        f"t={t_stat:.2f} p_one={t_p:.4f}"
    )
    lines.append(
        f"probe: mean={probes.mean():.4f} std={probes.std(ddof=1):.4f} "
        f"min={probes.min():.4f} max={probes.max():.4f} above={n_above_probe}/{n} "
        f"delta={probes.mean() - base_probe:+.4f} "
        f"t={tp_stat:.2f} p_one={tp_p:.4f}"
    )
    lines.append(
        f"val gain mean={val_gains.mean():+.4f}; test gain mean={test_gains.mean():+.4f}; "
        f"transfer={test_gains.mean() / val_gains.mean() * 100:.0f}%"
    )
    total = sum(statuses.values())
    lines.append(
        f"proposals: total={total}, accepted={statuses['accepted']} ({statuses['accepted']/total*100:.1f}%), "
        f"rejected={statuses['rejected']} ({statuses['rejected']/total*100:.1f}%), "
        f"error={statuses['error']} ({statuses['error']/total*100:.1f}%)"
    )
    lines.append("error types:")
    for k, v in Counter(errors).most_common():
        lines.append(f"  {v}x {k}")

    text = "\n".join(lines) + "\n"
    (OUT / "ablation_t035.txt").write_text(text, encoding="utf-8")
    with open(OUT / "ablation_t035_seeds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(text)


if __name__ == "__main__":
    main()