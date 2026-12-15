"""The RSI loop.

One generation is:

    select parent from archive
      -> ask the proposer for a patch that rewrites the harness
      -> apply the patch, compile it, smoke-test it on a small episode
      -> evaluate on the validation environment set
      -> accept into the archive if it beats its parent
      -> log everything (including the raw answer and the resulting source)

The loop never touches the oracle on behalf of the proposer: the proposer sees
only aggregate scores, exactly like an engineer reading benchmark output.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from dataclasses import asdict
from typing import Dict, List, Optional

from .archive import Archive
from .sandbox import EpisodeResult, run_episode

TRAIN_ENVS = [0, 1]
VAL_ENVS = [2, 3, 4, 5]
TEST_ENVS = [6, 7, 8, 9]


def evaluate_source(
    source: str,
    env_ids: List[int],
    budget: int = 128,
    timeout: float = 120.0,
    cache: Optional[Dict] = None,
) -> Dict:
    key = (hashlib.sha256(source.encode()).hexdigest(), tuple(env_ids), budget)
    if cache is not None and key in cache:
        return cache[key]
    results: List[EpisodeResult] = []
    for i, env in enumerate(env_ids):
        results.append(run_episode(source, env_id=env, seed=1000 * env + i, budget=budget, timeout=timeout))
    ok = [r for r in results if r.ok]
    out = {
        "mean": sum(r.fitness for r in ok) / max(1, len(ok)),
        "success_rate": len(ok) / max(1, len(results)),
        "target": sum(r.target for r in ok) / max(1, len(ok)),
        "offtarget": sum(r.offtarget for r in ok) / max(1, len(ok)),
        "penalty": sum(r.penalty for r in ok) / max(1, len(ok)),
        "n_eval": sum(r.n_eval for r in ok) / max(1, len(ok)),
        "seconds": sum(r.seconds for r in results),
        "episodes": [asdict(r) for r in results],
        "violations": sorted({v for r in results for v in r.violations}),
        "errors": [r.error for r in results if not r.ok][:2],
    }
    if cache is not None:
        cache[key] = out
    return out


def _feedback_text(parent_score: float, val: Dict, best_score: float, best_gen: int,
                   gen: int, failures: int, budget: int) -> str:
    lines = [
        f"generation: {gen}",
        f"parent score (selection metric): {parent_score:.4f}",
        f"best validation score so far: {best_score:.4f} (generation {best_gen})",
        "parent channel means on the 3 validation episodes:",
        f"  target={val['target']:.3f}  offtarget={val['offtarget']:.3f}  penalty={val['penalty']:.3f}",
        f"  evaluations used per episode: {val['n_eval']:.0f} / {budget}",
        f"  runtime per episode: {val['seconds']/max(1,len(val['episodes'])):.1f}s",
        f"episode success rate: {val['success_rate']:.2f}",
    ]
    if failures:
        lines.append(f"proposals that failed to run so far: {failures}")
    if val["violations"]:
        lines.append(f"sandbox violations observed: {val['violations']}")
    return "\n".join(lines)


def _history_text(records: List[Dict], k: int = 6) -> str:
    if not records:
        return "(no previous edits)"
    rows = []
    for r in records[-k:]:
        status = "ACCEPTED" if r.get("accepted") else ("FAILED" if r.get("error") else "rejected")
        idea = (r.get("idea") or "")[:60]
        rows.append(
            f"gen {r['gen']:>2}: {r['parent_score']:.3f} -> {r['child_score']:.3f} "
            f"[{status}] loc {r['loc_before']}->{r['loc_after']}"
            + (f" idea={idea}" if idea else "")
            + (f" error={r['error'][:70]}" if r.get("error") else "")
        )
    return "\n".join(rows)


def _strip(src: str) -> str:
    """去掉注释、docstring 与空白，用于识别"只改了注释"的空转补丁。"""
    src = re.sub(r'"""[\s\S]*?"""', "", src)
    src = re.sub(r"'''[\s\S]*?'''", "", src)
    src = re.sub(r"#[^\n]*", "", src)
    return re.sub(r"\s+", "", src)


def _check(prop, parent_source: str) -> str:
    if prop.error:
        return prop.error
    if not prop.code.strip():
        return "empty program"
    if prop.code.strip() == parent_source.strip():
        return "no change: the patch produced an identical program"
    if _strip(prop.code) == _strip(parent_source):
        return ("no semantic change: the patch only edits comments, docstrings or "
                "whitespace. Change an executable statement.")
    try:
        compile(prop.code, "<candidate>", "exec")
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"
    return ""


def propose_with_repair(proposer, source: str, feedback: str, history: str,
                        numeric_only: bool, smoke_env: int, max_repairs: int = 3):
    prop = proposer.propose(source, feedback, history, numeric_only=numeric_only)
    error = _check(prop, source)
    if not error:
        probe = run_episode(prop.code, env_id=smoke_env, seed=7, budget=32, timeout=90)
        if not probe.ok:
            error = probe.error or "runtime error"
    attempts = 0
    while error and attempts < max_repairs:
        attempts += 1
        prop = proposer.repair(prop.code or source, error)
        error = _check(prop, source)
        if not error:
            probe = run_episode(prop.code, env_id=smoke_env, seed=7, budget=32, timeout=90)
            if not probe.ok:
                error = probe.error or "runtime error"
    return prop, error


def run_loop(
    seed_source: str,
    proposer,
    condition: str = "rsi",
    generations: int = 15,
    budget: int = 128,
    out_dir: str = "runs/rsi",
    llm_seed: int = 0,
    numeric_only: bool = False,
    select_on: str = "val",
    margin: float = 0.015,
    verbose: bool = True,
) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "proposals"), exist_ok=True)
    rng = random.Random(llm_seed)
    cache: Dict = {}
    archive = Archive(capacity=32)
    events = open(os.path.join(out_dir, "events.jsonl"), "w", encoding="utf-8")

    def log(obj: Dict) -> None:
        obj["t"] = time.time()
        events.write(json.dumps(obj, ensure_ascii=False) + "\n")
        events.flush()

    # --- seed -------------------------------------------------------------
    seed_val = evaluate_source(seed_source, VAL_ENVS, budget, cache=cache)
    seed_train = evaluate_source(seed_source, TRAIN_ENVS, budget, cache=cache)
    seed_node = archive.add(seed_source, seed_val["mean"], gen=0, parent=None,
                            train_score=seed_train["mean"], detail={"val": seed_val}, origin="seed")
    log({"type": "seed", "node": seed_node.node_id, "val": seed_val["mean"], "train": seed_train["mean"],
         "detail": seed_val, "loc": len(seed_source.splitlines())})
    best_score, best_gen = seed_node.score, 0
    best_select, best_node_id = seed_node.score, seed_node.node_id
    records: List[Dict] = []
    failures = 0

    # --- generations ------------------------------------------------------
    for gen in range(1, generations + 1):
        if condition == "restart":
            parent = seed_node
        elif condition == "noarchive":
            parent = archive.best()
        else:
            parent = archive.sample_parent(rng, mode="score")

        parent_val = parent.detail.get("val", seed_val)
        parent_select = parent.train_score if select_on == "train" else parent.score
        feedback = _feedback_text(parent_select, parent_val, best_score, best_gen, gen, failures, budget)
        history = _history_text(records)

        t0 = time.time()
        prop, error = propose_with_repair(
            proposer, parent.source, feedback, history, numeric_only,
            smoke_env=VAL_ENVS[gen % len(VAL_ENVS)],
        )
        propose_s = time.time() - t0

        rec = {
            "type": "proposal", "gen": gen, "parent": parent.node_id,
            "parent_score": parent.score, "condition": condition,
            "seconds": propose_s, "model": getattr(proposer, "model", "unknown"),
            "loc_before": len(parent.source.splitlines()),
            "loc_after": len(prop.code.splitlines()) if prop.code else 0,
            "raw_chars": len(prop.raw), "idea": prop.idea, "error": error,
            "patch": prop.patch,
        }
        if prop.code:
            with open(os.path.join(out_dir, "proposals", f"gen_{gen:02d}.py"), "w", encoding="utf-8") as f:
                f.write(prop.code)

        if error:
            failures += 1
            rec.update({"accepted": False, "child_score": 0.0, "status": "error"})
            records.append(rec)
            log(rec)
            if verbose:
                print(f"[{gen:02d}] error: {error[:110]}")
            continue

        val = evaluate_source(prop.code, VAL_ENVS, budget, cache=cache)
        train_eval = evaluate_source(prop.code, TRAIN_ENVS, budget, cache=cache) if select_on == "train" else val
        select_score = train_eval["mean"] if select_on == "train" else val["mean"]
        accepted = select_score > parent_select + margin
        if condition == "restart":
            accepted = True

        node = archive.add(prop.code, val["mean"], gen=gen, parent=parent.node_id,
                           train_score=train_eval["mean"], detail={"val": val}, origin="mutation")
        node.accepted = accepted
        if not accepted:
            # a failed candidate is recorded in the log but never enters the
            # archive: sampling from it would burn generations on dead branches
            archive.nodes.remove(node)
            if parent is not None:
                parent.n_children = max(0, parent.n_children - 1)
        if accepted and select_score > best_select:
            best_select, best_gen, best_node_id = select_score, gen, node.node_id
        if accepted and node.score > best_score:
            best_score = node.score

        rec.update({
            "child": node.node_id, "accepted": bool(accepted),
            "child_score": node.score, "status": "accepted" if accepted else "rejected",
            "detail": val, "source": prop.code, "hash": hashlib.sha256(prop.code.encode()).hexdigest()[:12],
        })
        records.append(rec)
        log(rec)
        if accepted:
            with open(os.path.join(out_dir, f"gen_{gen:02d}_node{node.node_id}.py"), "w", encoding="utf-8") as f:
                f.write(prop.code)
        if verbose:
            flag = "+" if accepted else " "
            print(f"[{gen:02d}] {parent.node_id} {parent.score:.3f} -> {node.score:.3f} {flag} "
                  f"({propose_s:.0f}s, loc {rec['loc_before']}->{rec['loc_after']})")

    # --- final evaluation -------------------------------------------------
    best_node = archive.get(best_node_id) or archive.best()
    test_best = evaluate_source(best_node.source, TEST_ENVS, budget, cache=cache)
    test_seed = evaluate_source(seed_source, TEST_ENVS, budget, cache=cache)
    probe_best = evaluate_source(best_node.source, TEST_ENVS, budget=32, cache=cache)
    probe_seed = evaluate_source(seed_source, TEST_ENVS, budget=32, cache=cache)

    summary = {
        "condition": condition,
        "generations": generations,
        "seed_val": seed_val["mean"],
        "best_val": best_node.score,
        "best_gen": best_gen,
        "best_node": best_node.node_id,
        "test_best": test_best["mean"],
        "test_seed": test_seed["mean"],
        "probe32_best": probe_best["mean"],
        "probe32_seed": probe_seed["mean"],
        "n_accepted": sum(1 for r in records if r.get("accepted")),
        "n_failed": sum(1 for r in records if r.get("error")),
        "margin": margin,
        "loc_best": len(best_node.source.splitlines()),
        "test_detail": test_best,
        "probe_detail": probe_best,
        "archive": [
            {"id": n.node_id, "gen": n.gen, "parent": n.parent, "score": n.score,
             "children": n.n_children, "origin": n.origin}
            for n in archive.nodes
        ],
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "best_harness.py"), "w", encoding="utf-8") as f:
        f.write(best_node.source)
    events.close()
    return summary


