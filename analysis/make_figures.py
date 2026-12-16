# -*- coding: utf-8 -*-
"""汇总 runs/ 下的实验结果，输出表格与图。

用法：
    python -m analysis.make_figures            # 读 runs/，写 analysis/out/
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "analysis" / "out"
OUT.mkdir(parents=True, exist_ok=True)

COND_STYLE = {
    "seed": ("#555555", "o", "Seed harness (no loop)"),
    "rsi": ("#1f77b4", "o", "RSI (code patches, val gate)"),
    "numeric": ("#ff7f0e", "s", "Numeric-only edits"),
    "noval": ("#2ca02c", "^", "No validation gate (train select)"),
}

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.dpi": 300, "font.family": "DejaVu Sans",
})


def load_runs():
    runs = {}
    for d in sorted(RUNS.glob("*/*")):
        cond, seed = d.parent.name, d.name
        if not (d / "summary.json").exists():
            continue
        try:
            summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        events = []
        ev = d / "events.jsonl"
        if ev.exists():
            for line in ev.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        runs[(cond, seed)] = {"summary": summ, "events": events}
    return runs


def trajectory(events, seed_val):
    """返回每一代结束时的 best-so-far 验证分数。"""
    xs, ys, best = [0], [seed_val], seed_val
    for e in events:
        if e.get("type") != "proposal":
            continue
        gen = e.get("gen", 0)
        if e.get("accepted") and e.get("child_score") is not None:
            best = max(best, e["child_score"])
        xs.append(gen)
        ys.append(best)
    return xs, ys


def table(runs):
    rows = []
    for (cond, seed), r in sorted(runs.items()):
        s = r["summary"]
        rows.append({
            "condition": cond, "seed": seed,
            "seed_val": s.get("seed_val"), "best_val": s.get("best_val"),
            "test_seed": s.get("test_seed"), "test_best": s.get("test_best"),
            "probe32_seed": s.get("probe32_seed"), "probe32_best": s.get("probe32_best"),
            "accepted": s.get("n_accepted"), "failed": s.get("n_failed"),
            "gens": s.get("generations"), "loc_best": s.get("loc_best"),
        })
    return rows


def agg(rows, cond, key):
    vals = [r[key] for r in rows if r["condition"] == cond and r[key] is not None]
    return (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, len(vals)) if vals else (None, None, 0)


def fig_convergence(runs):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9),
                             gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    for cond in ["rsi", "numeric", "noval"]:
        seeds = [r for (c, _), r in runs.items() if c == cond]
        if not seeds:
            continue
        maxgen = max(max(trajectory(r["events"], r["summary"].get("seed_val", 0))[0]) for r in seeds)
        grid = np.arange(0, maxgen + 1)
        stack = []
        for r in seeds:
            xs, ys = trajectory(r["events"], r["summary"].get("seed_val", 0))
            d = dict(zip(xs, ys))
            stack.append([d.get(g, d[max(k for k in d if k <= g)]) for g in grid])
        stack = np.array(stack)
        color, marker, label = COND_STYLE[cond]
        ax.plot(grid, stack.mean(0), color=color, marker=marker, ms=2.6, lw=1.2, label=label)
        if len(stack) > 1:
            ax.fill_between(grid, stack.mean(0) - stack.std(0), stack.mean(0) + stack.std(0),
                            color=color, alpha=0.15, lw=0)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Validation fitness (best so far)")
    ax.set_title("(a) Selection trajectory", fontsize=9)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=6.6, loc="lower right")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))

    # (b) 最终测试分数：每个种子一个点
    ax = axes[1]
    conds = [c for c in ["rsi", "numeric", "noval"] if any(k[0] == c for k in runs)]
    for i, cond in enumerate(conds):
        vals = [r["summary"]["test_best"] for (c, _), r in runs.items() if c == cond]
        color, marker, _ = COND_STYLE[cond]
        jitter = np.linspace(-0.08, 0.08, len(vals))
        ax.scatter(i + jitter, vals, color=color, s=18, zorder=3, marker=marker)
        ax.hlines(np.mean(vals), i - 0.22, i + 0.22, color=color, lw=2)
    base = [r["summary"]["test_seed"] for (c, _), r in runs.items() if c == "seed"]
    if base:
        ax.axhline(np.mean(base), color="#555555", ls="--", lw=0.9)
        ax.text(0.99, np.mean(base) + 0.004, "seed harness", ha="right",
                fontsize=6.5, color="#555555", transform=ax.get_yaxis_transform())
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(conds, fontsize=8)
    ax.set_xlim(-0.5, len(conds) - 0.5)
    ax.set_title("(b) Final test score", fontsize=9)
    ax.grid(axis="y", alpha=0.25, lw=0.5)

    fig.tight_layout()
    p = OUT / "fig1_convergence.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_bars(rows):
    conds = [c for c in ["rsi", "numeric", "noval"] if any(r["condition"] == c for r in rows)]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
    specs = [("test_best", "Test score (128 evals)"), ("probe32_best", "Test score (32 evals)")]
    for ax, (key, title) in zip(axes[:2], specs):
        means, errs = [], []
        for c in conds:
            m, s, n = agg(rows, c, key)
            means.append(m if m is not None else 0)
            errs.append(s if s else 0)
        cols = [COND_STYLE[c][0] for c in conds]
        ax.bar(range(len(conds)), means, yerr=errs, color=cols, alpha=0.85, capsize=3,
               error_kw={"lw": 0.8})
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(conds, fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        for i, m in enumerate(means):
            ax.text(i, m + errs[i] + 0.012, f"{m:.2f}", ha="center", va="bottom", fontsize=7)

    # (c) 选择增益 vs 测试增益：对角线以上为"验证集高估"
    ax = axes[2]
    for c in conds:
        dx = [r["best_val"] - r["seed_val"] for r in rows if r["condition"] == c]
        dy = [r["test_best"] - r["test_seed"] for r in rows if r["condition"] == c]
        ax.scatter(dx, dy, s=16, color=COND_STYLE[c][0], label=c, marker=COND_STYLE[c][1])
    lim_x = [-0.05, 0.30]
    lim_y = [-0.09, 0.22]
    ax.plot(lim_x, lim_x, ls="--", lw=0.8, color="#888888")
    ax.axhline(0, lw=0.6, color="#bbbbbb")
    ax.axvline(0, lw=0.6, color="#bbbbbb")
    ax.set_xlim(lim_x)
    ax.set_ylim(lim_y)
    ax.set_xlabel("Δ validation", fontsize=8)
    ax.set_ylabel("Δ test", fontsize=8)
    ax.set_title("(c) Selection gain vs test gain", fontsize=9)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    p = OUT / "fig2_bars.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


# 编辑类型：用 IDEA 行与补丁文本做关键词归类
RULES = [
    ("probe_measure", r"\bprobe|measure|identif|infer|rank\b|ranking|探测|识别|推断"),
    ("order_spacing", r"spacing|relative order|ordered|order of|\bgap\b|顺序|间距"),
    ("motif_insert", r"insert|motif|consensus|插入"),
    ("search_tuning", r"batch|local search|mutat|temperature|elite|probab|sample|population|width|局部|采样|批次"),
    ("budget_efficiency", r"budget|remaining|reuse|cache|conserv|成本|预算"),
]


def classify(text):
    hits = [name for name, pat in RULES if re.search(pat, text, re.I)]
    return hits[0] if hits else "other"


def edit_stats(runs):
    stats = {}
    for (cond, seed), r in runs.items():
        for e in r["events"]:
            if e.get("type") != "proposal":
                continue
            st = stats.setdefault(cond, {"total": 0, "accepted": 0, "rejected": 0,
                                         "error": 0, "kinds": {}, "secs": [], "acc_kinds": {}})
            st["total"] += 1
            st["secs"].append(e.get("seconds") or 0)
            if e.get("error"):
                st["error"] += 1
            elif e.get("accepted"):
                st["accepted"] += 1
            else:
                st["rejected"] += 1
            # 只用模型自述的 IDEA 归类，避免把补丁文本里的关键词误当意图
            idea = e.get("idea") or ""
            k = classify(idea) if idea else "unspecified"
            st["kinds"][k] = st["kinds"].get(k, 0) + 1
            if e.get("accepted"):
                st["acc_kinds"][k] = st["acc_kinds"].get(k, 0) + 1
    lines = ["| condition | proposals | accepted | rejected | errored | median s |",
             "|---|---|---|---|---|---|"]
    for cond, s in sorted(stats.items()):
        med = float(np.median(s["secs"])) if s["secs"] else 0
        lines.append(f"| {cond} | {s['total']} | {s['accepted']} | {s['rejected']} | {s['error']} | {med:.0f} |")
    lines += ["", "| condition | stated edit kind | proposals | accepted |", "|---|---|---|---|"]
    for cond, s in sorted(stats.items()):
        for k, n in sorted(s["kinds"].items(), key=lambda kv: -kv[1]):
            lines.append(f"| {cond} | {k} | {n} | {s['acc_kinds'].get(k, 0)} |")
    return "\n".join(lines)


def main():
    runs = load_runs()
    if not runs:
        print("no completed runs in", RUNS)
        return
    rows = table(runs)
    import csv
    with open(OUT / "runs_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("| condition | seed | seed_val | best_val | test_seed | test_best | probe32_seed | probe32_best | acc | fail | gen |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print("| {condition} | {seed} | {seed_val:.3f} | {best_val:.3f} | {test_seed:.3f} | {test_best:.3f} | "
              "{probe32_seed:.3f} | {probe32_best:.3f} | {accepted} | {failed} | {gens} |".format(**r))

    print("\nAggregates:")
    for c in ["seed", "rsi", "numeric", "noval"]:
        vals = [(r["test_best"], r["probe32_best"]) for r in rows if r["condition"] == c]
        if vals:
            a = np.array(vals)
            print(f"{c:8s} n={len(vals)} test={a[:,0].mean():.3f}±{a[:,0].std(ddof=1) if len(vals)>1 else 0:.3f} "
                  f"probe32={a[:,1].mean():.3f}")

    print("\n" + edit_stats(runs))
    print("fig1:", fig_convergence(runs))
    print("fig2:", fig_bars(rows))


if __name__ == "__main__":
    main()