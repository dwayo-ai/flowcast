"""Workflow spec: YAML -> a tree of nodes.

Node kinds:
  llm       one model call (tokens in/out, retries)
  tool      a non-LLM call with fixed latency and cost
  sequence  children run one after another
  parallel  children run together (cost adds, latency is the slowest child)
  loop      children repeat `iterations` times (int, {min, max}, or {dist: {n: weight}})
  branch    one of several `options` runs, chosen by probability `p`
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import yaml

KINDS = {"llm", "tool", "sequence", "parallel", "loop", "branch"}


class SpecError(ValueError):
    pass


@dataclass
class Node:
    kind: str
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    children: list["Node"] = field(default_factory=list)
    probs: Optional[list[float]] = None  # branch only
    estimated: list[str] = field(default_factory=list)  # fields guessed, not measured


def _num(d: dict, key: str, where: str, default=None, minimum=0.0):
    v = d.get(key, default)
    if v is None:
        raise SpecError(f"{where}: missing '{key}'")
    if not isinstance(v, (int, float)) or isinstance(v, bool) or v < minimum:
        raise SpecError(f"{where}: '{key}' must be a number >= {minimum}, got {v!r}")
    return v


def default_name(kind: str, path: str) -> str:
    return f"{kind}@{path}"


def _parse(raw: Any, path: str) -> Node:
    if not isinstance(raw, dict):
        raise SpecError(f"{path}: step must be a mapping")
    kind = raw.get("type")
    if kind not in KINDS:
        raise SpecError(f"{path}: 'type' must be one of {sorted(KINDS)}, got {kind!r}")
    name = str(raw.get("name") or default_name(kind, path))
    where = f"{path} ({name})"
    node = Node(kind=kind, name=name)
    est = raw.get("estimated", [])
    if not isinstance(est, list):
        raise SpecError(f"{where}: 'estimated' must be a list of field names")
    node.estimated = [str(e) for e in est]

    if kind == "llm":
        if "model" not in raw:
            raise SpecError(f"{where}: llm step needs 'model'")
        node.params = {
            "model": str(raw["model"]),
            "input_tokens": _num(raw, "input_tokens", where),
            "output_tokens": _num(raw, "output_tokens", where),
            "variance": _num(raw, "variance", where, default=0.25),
            "retries": int(_num(raw, "retries", where, default=0)),
            "failure_rate": _num(raw, "failure_rate", where, default=0.0),
        }
        for k in ("price_input", "price_output", "ttft_ms", "tps"):
            if k in raw:
                node.params[k] = _num(raw, k, where)
        if node.params["failure_rate"] > 1:
            raise SpecError(f"{where}: 'failure_rate' must be between 0 and 1")
    elif kind == "tool":
        node.params = {
            "latency_ms": _num(raw, "latency_ms", where),
            "cost_usd": _num(raw, "cost_usd", where, default=0.0),
            "variance": _num(raw, "variance", where, default=0.3),
            "retries": int(_num(raw, "retries", where, default=0)),
            "failure_rate": _num(raw, "failure_rate", where, default=0.0),
        }
    else:
        key = "options" if kind == "branch" else "steps"
        kids = raw.get(key)
        if not isinstance(kids, list) or not kids:
            raise SpecError(f"{where}: needs a non-empty '{key}' list")
        if kind == "branch":
            probs = []
            for i, opt in enumerate(kids):
                if not isinstance(opt, dict):
                    raise SpecError(f"{where}.options[{i}]: must be a mapping")
                probs.append(_num(opt, "p", f"{where}.options[{i}]", default=None))
            total = sum(probs)
            if abs(total - 1.0) > 1e-6:
                raise SpecError(f"{where}: branch probabilities sum to {total}, expected 1")
            node.probs = probs
        node.children = [_parse(k, f"{path}.{i}") for i, k in enumerate(kids)]
        if kind == "loop":
            it = raw.get("iterations")
            if isinstance(it, int) and not isinstance(it, bool) and it >= 0:
                node.params["min"] = node.params["max"] = it
            elif isinstance(it, dict) and "min" in it and "max" in it and 0 <= it["min"] <= it["max"]:
                node.params["min"], node.params["max"] = int(it["min"]), int(it["max"])
            elif isinstance(it, dict) and isinstance(it.get("dist"), dict) and it["dist"]:
                try:
                    pairs = [(int(k), float(w)) for k, w in it["dist"].items()]
                except (TypeError, ValueError):
                    pairs = []
                if not pairs or any(k < 0 or w <= 0 for k, w in pairs):
                    raise SpecError(f"{where}: 'iterations.dist' must map counts >= 0 to weights > 0")
                node.params["dist"] = ([k for k, _ in pairs], [w for _, w in pairs])
                node.params["min"], node.params["max"] = min(k for k, _ in pairs), max(k for k, _ in pairs)
            else:
                raise SpecError(f"{where}: 'iterations' must be an int, {{min, max}} or {{dist: {{count: weight}}}}")
    return node


@dataclass
class Workflow:
    name: str
    root: Node


def load(path: str) -> Workflow:
    with open(path, encoding="utf-8") as f:
        return from_dict(yaml.safe_load(f))


def from_dict(doc: Any) -> Workflow:
    if not isinstance(doc, dict) or "steps" not in doc:
        raise SpecError("spec must be a mapping with a 'steps' list")
    root = _parse({"type": "sequence", "name": doc.get("name", "workflow"), "steps": doc["steps"]}, "steps")
    return Workflow(name=str(doc.get("name", "workflow")), root=root)
