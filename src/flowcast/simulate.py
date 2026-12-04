"""Monte Carlo forecast of cost (USD) and latency (ms) for one workflow run.

Token counts and latencies are sampled lognormal around the spec's mean
(`variance` is the log-space sigma), so the mean is preserved and the tail is
right-skewed like real traffic. Failed attempts are billed and take full time.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .spec import Node, Workflow


@dataclass
class StepStats:
    cost: float = 0.0
    latency: float = 0.0


@dataclass
class Result:
    costs: list[float]
    latencies: list[float]
    steps: dict[str, StepStats] = field(default_factory=dict)  # mean per run
    runs: int = 0


def _lognormal(rng: random.Random, mean: float, sigma: float) -> float:
    if mean <= 0 or sigma <= 0:
        return mean
    return rng.lognormvariate(math.log(mean) - sigma * sigma / 2, sigma)


def _attempts(rng: random.Random, retries: int, failure_rate: float) -> int:
    n = 1
    while n <= retries and rng.random() < failure_rate:
        n += 1
    return n


def lookup_model(prices: dict, model: str) -> dict | None:
    """Exact match, else the longest price key that prefixes `model` (so dated ids like gpt-4o-2024-08-06 resolve)."""
    if model in prices:
        return prices[model]
    keys = [k for k in prices if model.startswith(k)]
    return prices[max(keys, key=len)] if keys else None


class _Sim:
    def __init__(self, prices: dict, rng: random.Random):
        self.prices, self.rng = prices, rng
        self.acc: dict[str, StepStats] = {}

    def _record(self, name: str, cost: float, lat: float) -> None:
        s = self.acc.setdefault(name, StepStats())
        s.cost += cost
        s.latency += lat

    def run(self, n: Node) -> tuple[float, float]:
        return getattr(self, "_" + n.kind)(n)

    def _llm(self, n: Node):
        p, rng = n.params, self.rng
        base = lookup_model(self.prices, p["model"])
        if base is None and not all(k in p for k in ("price_input", "price_output", "ttft_ms", "tps")):
            raise KeyError(
                f"step '{n.name}': unknown model '{p['model']}'. Add it to your prices file "
                "or set price_input, price_output, ttft_ms and tps on the step."
            )
        base = base or {}
        pin = p.get("price_input", base.get("input"))
        pout = p.get("price_output", base.get("output"))
        ttft = p.get("ttft_ms", base.get("ttft_ms"))
        tps = p.get("tps", base.get("tps"))
        cost = lat = 0.0
        for _ in range(_attempts(rng, p["retries"], p["failure_rate"])):
            tin = _lognormal(rng, p["input_tokens"], p["variance"])
            tout = _lognormal(rng, p["output_tokens"], p["variance"])
            cost += (tin * pin + tout * pout) / 1e6
            lat += _lognormal(rng, ttft, p["variance"] / 2) + tout / tps * 1000
        self._record(n.name, cost, lat)
        return cost, lat

    def _tool(self, n: Node):
        p = n.params
        k = _attempts(self.rng, p["retries"], p["failure_rate"])
        cost = p["cost_usd"] * k
        lat = sum(_lognormal(self.rng, p["latency_ms"], p["variance"]) for _ in range(k))
        self._record(n.name, cost, lat)
        return cost, lat

    def _sequence(self, n: Node):
        c = l = 0.0
        for ch in n.children:
            dc, dl = self.run(ch)
            c, l = c + dc, l + dl
        return c, l

    def _parallel(self, n: Node):
        res = [self.run(ch) for ch in n.children]
        return sum(r[0] for r in res), max(r[1] for r in res)

    def _loop(self, n: Node):
        if "dist" in n.params:
            times = self.rng.choices(*n.params["dist"])[0]
        else:
            times = self.rng.randint(n.params["min"], n.params["max"])
        c = l = 0.0
        for _ in range(times):
            dc, dl = self._sequence(n)
            c, l = c + dc, l + dl
        return c, l

    def _branch(self, n: Node):
        pick = self.rng.choices(n.children, weights=n.probs)[0]
        return self.run(pick)


def simulate(wf: Workflow, prices: dict, runs: int = 5000, seed: int | None = 0) -> Result:
    rng = random.Random(seed)
    sim = _Sim(prices, rng)
    costs, lats = [], []
    for _ in range(runs):
        c, l = sim.run(wf.root)
        costs.append(c)
        lats.append(l)
    steps = {k: StepStats(v.cost / runs, v.latency / runs) for k, v in sim.acc.items()}
    return Result(costs, lats, steps, runs)


def percentile(xs: list[float], q: float) -> float:
    s = sorted(xs)
    i = min(len(s) - 1, max(0, math.ceil(q / 100 * len(s)) - 1))
    return s[i]


def summarize(xs: list[float]) -> dict[str, float]:
    return {
        "mean": sum(xs) / len(xs),
        "p50": percentile(xs, 50),
        "p95": percentile(xs, 95),
        "p99": percentile(xs, 99),
    }
