"""Parent-side sandbox: runs one candidate harness for one episode."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .motifs import as_dict, build_library
from .oracle import LENGTH, Oracle

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBRARY_JSON = as_dict(build_library())


@dataclass
class EpisodeResult:
    env_id: int
    seed: int
    fitness: float
    target: float
    offtarget: float
    penalty: float
    n_eval: int
    ok: bool
    error: str = ""
    violations: List[str] = field(default_factory=list)
    best_seq: str = ""
    seconds: float = 0.0


def run_episode(
    source: str,
    env_id: int,
    seed: int,
    budget: int = 512,
    timeout: float = 120.0,
) -> EpisodeResult:
    oracle = Oracle(env_id)
    episode = {
        "length": LENGTH,
        "budget": budget,
        "seed": seed,
        "motifs": LIBRARY_JSON,
    }
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    t0 = time.time()
    proc = subprocess.Popen(
        [sys.executable, "-m", "rsicre._child"],
        cwd=REPO_ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
    )

    q: "queue.Queue[Optional[str]]" = queue.Queue()

    def _reader():
        assert proc.stdout is not None
        for line in proc.stdout:
            q.put(line)
        q.put(None)

    threading.Thread(target=_reader, daemon=True).start()
    assert proc.stdin is not None

    def send(obj) -> None:
        proc.stdin.write(json.dumps(obj) + "\n")
        proc.stdin.flush()

    deadline = t0 + timeout
    n_eval = 0
    violations: List[str] = []
    send({"type": "start", "episode": episode, "source": source})

    result: Dict = {}
    try:
        while True:
            remain = deadline - time.time()
            if remain <= 0:
                raise TimeoutError("episode timeout")
            try:
                line = q.get(timeout=min(remain, 5.0))
            except queue.Empty:
                if proc.poll() is not None:
                    break
                continue
            if line is None:
                break
            msg = json.loads(line)
            kind = msg.get("type")
            if kind == "eval":
                seqs = msg["seqs"]
                if n_eval + len(seqs) > budget:
                    violations.append("budget_overflow")
                    send({"type": "scores", "items": []})
                    break
                items = oracle.score_batch(seqs)
                n_eval += len(seqs)
                send({"type": "scores", "items": items})
            elif kind == "result":
                result = msg
                violations.extend(msg.get("violations", []))
                break
            elif kind == "error":
                result = {"__error__": msg.get("msg", "unknown")}
                violations.extend(msg.get("violations", []))
                break
    except TimeoutError:
        result = {"__error__": "timeout"}
    except Exception as exc:  # pragma: no cover - defensive
        result = {"__error__": f"{type(exc).__name__}: {exc}"}
    finally:
        try:
            proc.kill()
        except Exception:
            pass

    elapsed = time.time() - t0
    if not result:
        stderr = ""
        try:
            proc.wait(timeout=2)
            stderr = (proc.stderr.read() or "")[-800:] if proc.stderr else ""
        except Exception:
            pass
        return EpisodeResult(env_id, seed, 0.0, 0.0, 0.0, 1.0, n_eval, False,
                             error=("child process died: " + stderr.strip()) or "no result",
                             violations=violations, seconds=elapsed)
    if "__error__" in result:
        return EpisodeResult(env_id, seed, 0.0, 0.0, 0.0, 1.0, n_eval, False,
                             error=result["__error__"], violations=violations, seconds=elapsed)

    best_seq = result.get("best_seq", "")
    scored = oracle.score(best_seq)
    return EpisodeResult(
        env_id=env_id,
        seed=seed,
        fitness=scored["fitness"],
        target=scored["target"],
        offtarget=scored["offtarget"],
        penalty=scored["penalty"],
        n_eval=n_eval,
        ok=True,
        violations=violations,
        best_seq=best_seq,
        seconds=elapsed,
    )