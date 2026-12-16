"""Proposers: the component that rewrites the harness.

The proposer returns *patches* in the SEARCH/REPLACE format popularised by
AlphaEvolve, not whole files.  A 4B local model can reliably emit a short patch
even when it cannot reproduce a 100-line file, and patches give us a clean,
line-level record of what the system changed about itself -- which is what the
edit taxonomy in the report is built from.

Backends
--------
* `OllamaProposer`        local model through Ollama (default `qwen3.5:4b`)
* `OpenAICompatProposer`  any OpenAI-compatible endpoint
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

API_DOC = """\
=== What your program receives ===
ctx.length      int, sequence length (200)
ctx.budget      int, total evaluations allowed this episode (128)
ctx.remaining   int, evaluations left
ctx.rng         random.Random
ctx.motifs      dict: name -> {"consensus": str, "length": int, "pwm": 4xk numpy array}
ctx.evaluate(seqs)  list[str] -> list[dict] with keys
                    "fitness" (maximise), "target", "offtarget", "penalty"
ctx.log(msg)

=== Helper functions (already imported as `import dna`) ===
dna.random_seq(n, rng, gc=None)
dna.gc_content(seq)          dna.mutate(seq, rng, n_subs=1)
dna.revcomp(seq)             dna.repair_gc(seq, target, rng)
dna.hamming(a, b)            dna.find_sites(seq, pwm, threshold) -> [(pos, score)]
dna.insert_motif(seq, consensus, pos)
dna.motif_seq(consensus)

Only these helpers exist. Do not call any other dna.* function.
Allowed imports: dna, numpy, math, random, itertools, collections, statistics,
functools, bisect, heapq, string.

=== The hidden assay ===
Each episode draws a hidden grammar over the 12-motif library: exactly 4 of
the motifs are target motifs that must appear in a specific relative order
with preferred gaps between consecutive target motifs in [4, 17] bp; exactly 3
motifs form an off-target program that lowers the score; the remaining 5
motifs are neutral. GC content, homopolymer runs, low complexity and motif
over-copying are penalised. The grammar (which motifs, their order and gaps)
changes between episodes, so a hard-coded sequence or a hard-coded motif order
does not transfer.
"""

SYSTEM = """You are an expert programmer who improves search algorithms.
You reply with one IDEA line and SEARCH/REPLACE patch blocks. You never invent
helper functions that do not exist.

Answer in exactly this order:

IDEA: <one sentence describing the mechanism you add>
<<<<<<< SEARCH
<lines copied character for character from the program you are given>
=======
<replacement lines>
>>>>>>> REPLACE

Worked example (the SEARCH text below is copied from the seed program; when you
answer, copy from the program you are actually given, never from this example):

IDEA: spend fewer evaluations on random sampling so more budget goes to local search
<<<<<<< SEARCH
    n_init = min(48, max(8, ctx.budget // 3))
=======
    n_init = min(16, max(8, ctx.budget // 6))
>>>>>>> REPLACE

Hard requirements:
- every SEARCH line must exist in the current program, including indentation;
- the patch must change executable statements, not only comments or unused code;
- never rewrite the whole file; 1 to 3 small blocks only."""

PATCH_RULES = """\
Reply with 1 to 3 patch blocks in exactly this format:

<<<<<<< SEARCH
(lines copied exactly from the current program)
=======
(new lines)
>>>>>>> REPLACE

Rules:
- the SEARCH text must match the current program exactly, including indentation;
- keep every patch small: at most 25 lines in SEARCH and at most 25 lines in REPLACE;
- prefer several small blocks over one large block; never rewrite the whole file;
- keep the entry point `def solve(ctx):` and return one DNA string of length ctx.length;
- never exceed ctx.remaining evaluations;
- no file, network or clock access;
- do not add imports other than the allowed ones;
- after the patches, write one short line starting with `IDEA:` naming the mechanism you added.
"""

TASK_TEMPLATE = """\
Improve the Python program below. It searches DNA sequences to maximise an
unknown assay score (higher is better), once per episode, with a fresh hidden
grammar and a budget of 128 evaluations.

{api}

=== Current program ===
```python
{source}
```

=== How it performed ===
{feedback}

=== Recently tried edits ===
{history}

=== Your task ===
Make ONE substantive algorithmic improvement that should raise the final score.
Usually productive directions:
- probe single motifs first and infer which ones the assay rewards, instead of
  inserting random motifs;
- ctx.evaluate returns per-sequence `target`, `offtarget` and `penalty` channels:
  use `target` (not only scalar fitness) to identify which motifs belong to the
  target grammar and `offtarget` to exclude off-target motifs; then probe
  ordered combinations of the candidate target motifs at several gaps to infer
  relative order and preferred spacing;
- control the relative order and the spacing of the chosen motifs;
- keep the off-target channel low;
- spend the budget on exploration first and local search later;
- reuse every evaluation instead of restarting from scratch.

{patch_rules}
"""

REPAIR_TEMPLATE = """\
Your previous patch failed.

=== Failure ===
{error}

=== Current program ===
```python
{source}
```

Common causes of failure:
- a float was stored where a character was expected (keep sequences as str or list[str]);
- a dna.* helper was called that does not exist (only the documented ones do);
- the program asked for more evaluations than ctx.remaining;
- a dict (the result of ctx.evaluate) was compared with a float.

Emit corrected SEARCH/REPLACE patch blocks now.
"""


@dataclass
class Proposal:
    code: str            # resulting full source (after patching)
    raw: str             # raw model answer
    seconds: float
    model: str
    patch: str = ""      # the patch text itself
    idea: str = ""
    error: str = ""


BLOCK_RE = re.compile(
    r"<<<<<<<\s*SEARCH\s*\n(.*?)\n?=======\s*\n(.*?)\n?>>>>>>>\s*REPLACE", re.S
)


def extract_blocks(text: str) -> List[Tuple[str, str]]:
    return [(m.group(1), m.group(2)) for m in BLOCK_RE.finditer(text)]


def extract_idea(text: str) -> str:
    m = re.search(r"(?im)^\s*IDEA:\s*(.+)$", text)
    return m.group(1).strip()[:200] if m else ""


def apply_blocks(source: str, blocks: List[Tuple[str, str]]) -> Tuple[str, str]:
    """Apply SEARCH/REPLACE blocks sequentially.

    Unmatched blocks are skipped (a small model sometimes emits an extra block
    that quotes the format example); the patch only fails when nothing applies.
    """
    cur = source
    applied, skipped = 0, []
    for i, (old, new) in enumerate(blocks, 1):
        old_norm = old.strip("\n")
        if not old_norm:
            skipped.append(f"block {i}: empty SEARCH text")
            continue
        if old_norm in cur:
            cur = cur.replace(old_norm, new.strip("\n"), 1)
            applied += 1
            continue
        pattern = re.escape(old_norm).replace(r"\ ", r"[ \t]+")
        pattern = pattern.replace(r"\n", r"[ \t]*\n[ \t]*")
        m = re.search(pattern, cur)
        if m:
            cur = cur[: m.start()] + new.strip("\n") + cur[m.end():]
            applied += 1
        else:
            head = old_norm.splitlines()[0][:80]
            skipped.append(f"block {i}: SEARCH text not found (starts with: {head!r})")
    if applied == 0:
        return cur, skipped[0] if skipped else "no patch applied"
    return cur, ""


NUM_RE = re.compile(r"\b\d+\.?\d*\b")


def numeric_only_ok(old: str, new: str) -> bool:
    """True when the two sources differ only in numeric literals / whitespace."""
    a = re.sub(r"\s+", "", NUM_RE.sub("N", old))
    b = re.sub(r"\s+", "", NUM_RE.sub("N", new))
    return a == b


class _Base:
    model: str = "unknown"

    def _chat(self, messages: List[Dict[str, str]]) -> str:  # pragma: no cover
        raise NotImplementedError

    def _build_task(self, source: str, feedback: str, history: str, numeric_only: bool) -> str:
        task = TASK_TEMPLATE.format(api=API_DOC, source=source, feedback=feedback,
                                    history=history, patch_rules=PATCH_RULES)
        if numeric_only:
            task += ("\nADDITIONAL CONSTRAINT: this time you may ONLY change numeric "
                     "constants (thresholds, batch sizes, iteration counts, probabilities). "
                     "Do not add, delete or restructure statements.\n")
        return task

    def propose(self, source: str, feedback: str, history: str, numeric_only: bool = False) -> Proposal:
        t0 = time.time()
        raw = self._chat([
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": self._build_task(source, feedback, history, numeric_only)},
        ])
        blocks = extract_blocks(raw)
        if not blocks:
            err = ("patch truncated: the answer ended before '>>>>>>> REPLACE'; "
                   "emit a smaller patch (<= 25 lines)" if "<<<<<<<" in raw else
                   "no SEARCH/REPLACE block found")
            return Proposal(source, raw, time.time() - t0, self.model, error=err)
        new_source, err = apply_blocks(source, blocks)
        idea = extract_idea(raw)
        if not err and numeric_only and not numeric_only_ok(source, new_source):
            err = "numeric-only constraint violated: the patch changes program structure"
        return Proposal(new_source, raw, time.time() - t0, self.model,
                        patch="\n\n".join(f"<<< {o[:60]} >>> {n[:60]}" for o, n in blocks),
                        idea=idea, error=err)

    def repair(self, source: str, error: str) -> Proposal:
        t0 = time.time()
        raw = self._chat([
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": REPAIR_TEMPLATE.format(error=error[-1200:], source=source)},
        ])
        blocks = extract_blocks(raw)
        if not blocks:
            return Proposal(source, raw, time.time() - t0, self.model, error="no patch block")
        new_source, err = apply_blocks(source, blocks)
        return Proposal(new_source, raw, time.time() - t0, self.model, idea=extract_idea(raw), error=err)


class OllamaProposer(_Base):
    def __init__(self, model: str = "Qwen3.5:4B", host: str = "http://127.0.0.1:11434",
                 temperature: float = 0.35, num_predict: int = 1100, think: bool = False):
        self.model = model
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.num_predict = num_predict
        self.think = think

    def _chat(self, messages: List[Dict[str, str]]) -> str:
        import requests

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": self.think,
            "options": {"temperature": self.temperature, "num_predict": self.num_predict, "top_p": 0.95},
        }
        r = requests.post(f"{self.host}/api/chat", json=payload, timeout=900)
        r.raise_for_status()
        return r.json().get("message", {}).get("content", "")


class OpenAICompatProposer(_Base):
    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None,
                 api_key: Optional[str] = None, temperature: float = 0.7, max_tokens: int = 1200):
        self.model = model or os.environ.get("RSI_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.environ.get("RSI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("RSI_API_KEY", "")
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _chat(self, messages: List[Dict[str, str]]) -> str:
        import time

        import requests

        last_err: Optional[Exception] = None
        for attempt in range(6):
            try:
                r = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"model": self.model, "messages": messages,
                          "temperature": self.temperature, "max_tokens": self.max_tokens},
                    timeout=900,
                )
                if r.status_code in (429, 500, 502, 503, 504):
                    wait = min(60.0, 4.0 * (2 ** attempt))
                    print(f"[proposer] HTTP {r.status_code}, retrying in {wait:.0f}s", flush=True)
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except requests.RequestException as e:  # network hiccup: back off and retry
                last_err = e
                time.sleep(min(30.0, 2.0 * (attempt + 1)))
        if last_err is not None:
            raise last_err
        raise RuntimeError(f"proposer failed after retries (last HTTP status {r.status_code})")


def get_proposer(name: str = "ollama", **kwargs):
    if name == "ollama":
        allowed = {"model", "host", "temperature", "num_predict", "think"}
        return OllamaProposer(**{k: v for k, v in kwargs.items() if k in allowed and v is not None})
    if name == "openai":
        return OpenAICompatProposer(**{k: v for k, v in kwargs.items() if v is not None})
    raise ValueError(f"unknown proposer backend: {name}")

