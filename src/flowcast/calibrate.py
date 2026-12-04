"""Replace hand-typed numbers in a workflow spec with numbers measured from traces.

Input is a spec (hand-written or from `flowcast scan`) plus JSONL spans (see
`flowcast.trace`). Steps are matched to spans by name. What gets measured:

  llm step    input/output tokens, token spread (`variance`), failure rate,
              retries seen, time to first token and tokens/s
  tool step   latency, latency spread, cost if the spans carry it, failure rate
  loop        the observed distribution of iteration counts per run
  branch      how often each option actually ran

Anything with no data keeps its old value and stays listed under `estimated`.
"""
from __future__ import annotations

import copy
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from .simulate import lookup_model
from .spec import default_name

MIN_SAMPLES = 30  # below this, say so: means are shaky and p95 is mostly noise

_ALIASES = {
    "input_tokens": ("input_tokens", "prompt_tokens", "gen_ai.usage.input_tokens"),
    "output_tokens": ("output_tokens", "completion_tokens", "gen_ai.usage.output_tokens"),
    "latency_ms": ("latency_ms", "duration_ms"),
    "model": ("model", "gen_ai.request.model", "gen_ai.response.model"),
    "run_id": ("run_id", "trace_id"),
}
_LEAVES = {"llm", "tool"}


@dataclass
class Report:
    doc: dict
    lines: list[str] = field(default_factory=list)  # what was measured
    warnings: list[str] = field(default_factory=list)


def load_spans(path: str) -> list[dict]:
    spans = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i}: not valid JSON ({e.msg})") from e
            spans.append(_normalize(raw))
    return spans


def _normalize(raw: dict) -> dict:
    s = dict(raw)
    for key, names in _ALIASES.items():
        for n in names:
            if raw.get(n) is not None:
                s[key] = raw[n]
                break
    s["error"] = bool(raw.get("error")) or str(raw.get("status", "")).lower() == "error"
    s["attempt"] = int(raw.get("attempt") or 1)
    if "type" not in s:
        s["type"] = "llm" if ("input_tokens" in s or "model" in s) else "tool"
    return s


# ---------- small statistics ----------

def _nums(spans: list[dict], key: str) -> list[float]:
    return [float(s[key]) for s in spans if isinstance(s.get(key), (int, float)) and not isinstance(s.get(key), bool)]


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _log_sigma(xs: list[float]) -> Optional[float]:
    ys = [math.log(x) for x in xs if x > 0]
    if len(ys) < 2:
        return None
    m = _mean(ys)
    return math.sqrt(sum((y - m) ** 2 for y in ys) / (len(ys) - 1))


def _ols(xs: list[float], ys: list[float]) -> Optional[tuple[float, float]]:
    n = len(xs)
    mx, my = _mean(xs), _mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if n < 2 or sxx <= 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b  # intercept, slope


# ---------- spec tree ----------

class _N:
    def __init__(self, raw: dict, kind: str, name: str, parent: Optional["_N"]):
        self.raw, self.kind, self.name, self.parent = raw, kind, name, parent
        self.children: list[_N] = []

    def ancestors(self):
        n = self.parent
        while n:
            yield n
            n = n.parent

    def leaves(self):
        if self.kind in _LEAVES:
            yield self
        for c in self.children:
            yield from c.leaves()

    def nodes(self):
        yield self
        for c in self.children:
            yield from c.nodes()


def _build(raw: dict, path: str, parent: Optional[_N]) -> _N:
    kind = raw["type"]
    n = _N(raw, kind, str(raw.get("name") or default_name(kind, path)), parent)
    key = "options" if kind == "branch" else "steps"
    for i, k in enumerate(raw.get(key, []) if kind not in _LEAVES else []):
        n.children.append(_build(k, f"{path}.{i}", n))
    return n


def _guaranteed_leaf(n: _N) -> Optional[_N]:
    """First leaf that runs every time `n` runs (reachable through sequence/parallel only)."""
    if n.kind in _LEAVES:
        return n
    if n.kind in ("sequence", "parallel"):
        for c in n.children:
            leaf = _guaranteed_leaf(c)
            if leaf:
                return leaf
    return None


class _Calib:
    def __init__(self, doc: dict, spans: list[dict], prices: dict):
        self.doc = copy.deepcopy(doc)
        self.prices = prices
        self.rep = Report(self.doc)
        self.root = _build({"type": "sequence", "name": self.doc.get("name", "workflow"), "steps": self.doc["steps"]}, "steps", None)
        self.spans = self._match_names(spans)
        self.by_name: dict[str, list[dict]] = {}
        for s in self.spans:
            self.by_name.setdefault(s.get("name"), []).append(s)
        self.runs = len({s["run_id"] for s in self.spans if s.get("run_id") is not None})

    def warn(self, msg: str) -> None:
        self.rep.warnings.append(msg)

    # -- naming --

    def _match_names(self, spans: list[dict]) -> list[dict]:
        names = {n.name for n in self.root.leaves()}
        seen = {s.get("name") for s in spans}
        stray = sorted(x for x in seen if x not in names and x is not None)
        free = sorted(names - seen)
        rename = {}
        for x in stray:
            # `fn@L41` in the trace vs `fn@L43` in the spec: same function, edited or older Python -> pair them if unambiguous
            fn = x.split("@L")[0]
            cands = [f for f in free if f.split("@L")[0] == fn and "@L" in f]
            same = [y for y in stray if y.split("@L")[0] == fn]
            if "@L" in x and len(cands) == 1 and len(same) == 1:
                rename[x] = cands[0]
                self.warn(f"matched trace step '{x}' to spec step '{cands[0]}' (same function, different line)")
        for x in stray:
            if x not in rename:
                self.warn(f"trace step '{x}' matches no step in the spec; ignored")
        return [{**s, "name": rename.get(s.get("name"), s.get("name"))} for s in spans]

    # -- counting --

    def _executions(self, n: _N) -> Optional[int]:
        """How many times `n` ran: runs it appeared in, or (inside a loop) first-attempt calls of a step that always runs with it."""
        if any(a.kind == "loop" for a in n.ancestors()):
            leaf = _guaranteed_leaf(n)
            if leaf is None:
                return None
            return sum(1 for s in self.by_name.get(leaf.name, []) if s["attempt"] == 1)
        runs = {s["run_id"] for l in n.leaves() for s in self.by_name.get(l.name, []) if s.get("run_id") is not None}
        return len(runs)

    def _reached(self, n: _N) -> Optional[int]:
        p = n.parent
        if p is None:
            return self.runs or None
        if p.kind in ("sequence", "parallel"):
            return self._reached(p)
        if p.kind == "branch":
            return self._executions(n)
        return None  # inside a loop: reach count varies per iteration

    # -- run --

    def run(self) -> Report:
        for n in self.root.nodes():
            if n.kind in _LEAVES:
                self._leaf(n)
        for n in self.root.nodes():
            if n.kind == "loop":
                self._loop(n)
            elif n.kind == "branch":
                self._branch(n)
        for n in self.root.nodes():
            if not n.raw.get("estimated"):
                n.raw.pop("estimated", None)
        for n in self.root.leaves():
            if not self.by_name.get(n.name):
                self.warn(f"no trace data for step '{n.name}'; keeping its numbers")
        return self.rep

    @staticmethod
    def _measured(raw: dict, *fields: str) -> None:
        est = raw.get("estimated")
        if est:
            raw["estimated"] = [e for e in est if e not in fields]

    def _leaf(self, n: _N) -> None:
        sp = self.by_name.get(n.name)
        if not sp:
            return
        raw, got = n.raw, []
        if len(sp) < MIN_SAMPLES:
            self.warn(f"'{n.name}': only {len(sp)} samples; treat its numbers as rough")

        errs = sum(1 for s in sp if s["error"])
        if max(s["attempt"] for s in sp) > 1:
            raw["retries"] = max(int(raw.get("retries", 0)), max(s["attempt"] for s in sp) - 1)
        if errs or raw.get("retries") or "failure_rate" in raw:
            raw["failure_rate"] = round(errs / len(sp), 4)
            got.append(f"failure_rate={raw['failure_rate']}")
            self._measured(raw, "failure_rate")

        if n.kind == "llm":
            self._llm(n, sp, got)
        else:
            lat = _nums(sp, "latency_ms")
            if lat:
                raw["latency_ms"] = round(_mean(lat), 2)
                sig = _log_sigma(lat)
                if sig is not None:
                    raw["variance"] = round(sig, 3)
                got.append(f"latency_ms={raw['latency_ms']}")
                self._measured(raw, "latency_ms")
            cost = _nums(sp, "cost_usd")
            if cost:
                raw["cost_usd"] = round(_mean(cost), 6)
                got.append(f"cost_usd={raw['cost_usd']}")
                self._measured(raw, "cost_usd")
        self.rep.lines.append(f"{n.name}: n={len(sp)} " + " ".join(got))

    def _llm(self, n: _N, sp: list[dict], got: list[str]) -> None:
        raw = n.raw
        models = {s["model"] for s in sp if s.get("model")}
        if raw.get("model") in (None, "UNKNOWN") and len(models) == 1:
            raw["model"] = models.pop()
            got.append(f"model={raw['model']}")
        elif models and raw.get("model") not in models:
            self.warn(f"'{n.name}': spec says model '{raw.get('model')}' but traces show {sorted(models)}")

        tin, tout = _nums(sp, "input_tokens"), _nums(sp, "output_tokens")
        sigmas = []
        for key, xs in (("input_tokens", tin), ("output_tokens", tout)):
            if xs:
                raw[key] = round(_mean(xs), 1)
                got.append(f"{key}={raw[key]}")
                self._measured(raw, key)
                s = _log_sigma(xs)
                if s is not None:
                    sigmas.append(s)
        if sigmas:
            raw["variance"] = round(_mean(sigmas), 3)
            got.append(f"variance={raw['variance']}")
        else:
            self.warn(f"'{n.name}': no token counts in traces (streaming calls?); token numbers unchanged")

        self._speed(n, sp, got)

    def _speed(self, n: _N, sp: list[dict], got: list[str]) -> None:
        """ttft_ms and tps from latency vs output tokens."""
        raw = n.raw
        both = [(s["output_tokens"], s["latency_ms"]) for s in sp
                if isinstance(s.get("output_tokens"), (int, float)) and isinstance(s.get("latency_ms"), (int, float))]
        if not both:
            return
        xs, ys = [float(a) for a, _ in both], [float(b) for _, b in both]
        ttfts = _nums(sp, "ttft_ms")
        ttft = tps = None
        if len(ttfts) >= len(sp) / 2 and ttfts:
            ttft = _mean(ttfts)
            decode_s = sum(max(0.0, y - ttft) for y in ys) / 1000
            tps = sum(xs) / decode_s if decode_s > 0 else None
        elif len(both) >= MIN_SAMPLES:
            fit = _ols(xs, ys)
            if fit and fit[1] > 0 and fit[0] >= 0:
                ttft, tps = fit[0], 1000 / fit[1]
        if ttft is None or tps is None:
            base = lookup_model(self.prices, raw.get("model", "")) or {}
            tps = raw.get("tps") or base.get("tps")
            if not tps:
                self.warn(f"'{n.name}': can't separate first-token delay from generation speed and no default speed is known")
                return
            ttft = max(0.0, _mean(ys) - _mean(xs) / tps * 1000)
            self.warn(f"'{n.name}': too little spread in output length to fit speed; kept tps={tps:g} and set ttft_ms so mean latency matches")
        raw["ttft_ms"], raw["tps"] = round(ttft, 1), round(tps, 1)
        got.append(f"ttft_ms={raw['ttft_ms']} tps={raw['tps']}")

    def _loop(self, n: _N) -> None:
        if any(a.kind == "loop" for a in n.ancestors()):
            self.warn(f"loop '{n.name}' is nested inside another loop; iteration counts not measured")
            return
        anchor = _guaranteed_leaf(n.children[0]) if len(n.children) == 1 else None
        if anchor is None:
            anchor = next((l for c in n.children for l in [_guaranteed_leaf(c)] if l), None)
        if anchor is None:
            self.warn(f"loop '{n.name}' has no step that always runs per iteration; iteration count not measured")
            return
        per_run = Counter(s["run_id"] for s in self.by_name.get(anchor.name, []) if s["attempt"] == 1 and s.get("run_id") is not None)
        if not per_run:
            self.warn(f"loop '{n.name}': no spans with a run_id for '{anchor.name}'; iteration count not measured")
            return
        counts = Counter(per_run.values())
        if len(counts) == 1:
            n.raw["iterations"] = next(iter(counts))
        else:
            n.raw["iterations"] = {"dist": {k: v for k, v in sorted(counts.items())}}
        self._measured(n.raw, "iterations")
        mean = sum(k * v for k, v in counts.items()) / sum(counts.values())
        self.rep.lines.append(f"loop around '{anchor.name}': {sum(counts.values())} entries, {mean:.2f} iterations on average (min {min(counts)}, max {max(counts)})")
        if sum(counts.values()) < MIN_SAMPLES:
            self.warn(f"loop around '{anchor.name}': only {sum(counts.values())} observations")

    def _branch(self, n: _N) -> None:
        skip = [c.raw.get("type") == "tool" and str(c.name).startswith("skip@") for c in n.children]
        counts = [None if s else self._executions(c) for c, s in zip(n.children, skip)]
        if any(c is None and not s for c, s in zip(counts, skip)):
            self.warn(f"branch '{n.name}': an option has no step that always runs; probabilities not measured")
            return
        if any(skip):
            reached = self._reached(n)
            if reached is None:
                self.warn(f"branch '{n.name}': can't tell how often it was reached; probabilities not measured")
                return
            rest = max(0, reached - sum(c for c in counts if c is not None))
            counts = [rest // max(1, sum(skip)) if s else c for c, s in zip(counts, skip)]
        total = sum(counts)
        if total == 0:
            self.warn(f"branch '{n.name}': no option was observed; probabilities not measured")
            return
        ps = [round(c / total, 6) for c in counts]
        ps[-1] = round(1 - sum(ps[:-1]), 6)
        for c, p in zip(n.children, ps):
            c.raw["p"] = p
        self._measured(n.raw, "p")
        self.rep.lines.append(f"branch '{n.name}': {total} observations, p = {', '.join(f'{p:.3f}' for p in ps)}")
        if total < MIN_SAMPLES:
            self.warn(f"branch '{n.name}': only {total} observations")


def calibrate(doc: dict, spans: list[dict], prices: dict) -> Report:
    """Return a copy of `doc` with measured numbers filled in, plus what changed."""
    if not isinstance(doc, dict) or "steps" not in doc:
        raise ValueError("spec must be a mapping with a 'steps' list")
    if not spans:
        raise ValueError("the trace file has no spans")
    return _Calib(doc, spans, prices).run()
