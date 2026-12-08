from __future__ import annotations

import argparse
import json
import os
import sys

import yaml

from . import __version__
from .calibrate import calibrate, load_spans
from .pricing import load_prices
from .scan import ScanError, scan
from .simulate import simulate, summarize
from .spec import Node, SpecError, from_dict


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="flowcast", description="Forecast AI workflow cost and latency before deployment.")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("spec", help="workflow YAML file")
    p.add_argument("--prices", help="JSON prices file (replaces the bundled defaults)")
    p.add_argument("--runs", type=int, default=5000, help="Monte Carlo runs (default 5000)")
    p.add_argument("--seed", type=int, default=0, help="random seed for reproducible output (default 0)")
    p.add_argument("--volume", type=int, help="workflow runs per month, to project monthly cost")
    p.add_argument("--max-cost", type=float, metavar="USD", help="fail (exit 1) if p95 cost per run exceeds this")
    p.add_argument("--max-p95-ms", type=float, metavar="MS", help="fail (exit 1) if p95 latency exceeds this")
    p.add_argument("--traces", metavar="FILE", help="JSONL spans from real runs; measured numbers override the ones in the spec (see `flowcast calibrate`)")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    return p


def _estimated(node: Node) -> list[str]:
    out = [f"{node.name}: {', '.join(node.estimated)}"] if node.estimated else []
    for c in node.children:
        out += _estimated(c)
    return out


def _fail(e: Exception) -> int:
    print(f"error: {e.args[0] if isinstance(e, KeyError) else e}", file=sys.stderr)
    return 2


def _dump(doc: dict, header: str, out: str | None) -> None:
    text = header + yaml.safe_dump(doc, sort_keys=False, default_flow_style=False)
    if out:
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {out}", file=sys.stderr)
    else:
        print(text, end="")


def _scan_main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="flowcast scan", description="Draft a workflow spec from Python source: LLM calls, tools, loops, branches, prompt sizes.")
    p.add_argument("path", help="a .py file or a directory of them")
    p.add_argument("--function", help="entry function (default: the one function nothing else calls)")
    p.add_argument("-o", "--output", help="write the spec here instead of stdout")
    args = p.parse_args(argv)
    try:
        doc, notes = scan(args.path, args.function)
    except (ScanError, OSError) as e:
        return _fail(e)
    header = (f"# Drafted by `flowcast scan {args.path}`. Counts, models, loop sizes and prompt templates come from the code.\n"
              "# Fields under `estimated` are placeholders: run real traffic through flowcast.trace and `flowcast calibrate` to measure them.\n")
    _dump(doc, header, args.output)
    for n in notes:
        print(f"note: {n}", file=sys.stderr)
    return 0


def _report(rep, out=sys.stderr) -> None:
    for line in rep.lines:
        print(f"measured  {line}", file=out)
    for w in rep.warnings:
        print(f"warning   {w}", file=out)


def _calibrate_main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="flowcast calibrate", description="Fill a spec with numbers measured from real traces.")
    p.add_argument("spec", help="workflow YAML (hand-written or from `flowcast scan`)")
    p.add_argument("traces", help="JSONL spans recorded with flowcast.trace")
    p.add_argument("--prices", help="JSON prices file (used for default generation speeds)")
    p.add_argument("-o", "--output", help="write the calibrated spec here instead of stdout")
    args = p.parse_args(argv)
    try:
        with open(args.spec, encoding="utf-8") as f:
            doc = yaml.safe_load(f)
        rep = calibrate(doc, load_spans(args.traces), load_prices(args.prices))
    except (ValueError, KeyError, OSError, yaml.YAMLError) as e:
        return _fail(e)
    _dump(rep.doc, f"# Calibrated from {args.traces}. `estimated` lists what is still a guess.\n", args.output)
    _report(rep)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["scan"]:
        return _scan_main(argv[1:])
    if argv[:1] == ["calibrate"]:
        return _calibrate_main(argv[1:])
    args = _build_parser().parse_args(argv)
    if args.runs < 1:
        print("error: --runs must be >= 1", file=sys.stderr)
        return 2
    rep = None
    try:
        with open(args.spec, encoding="utf-8") as f:
            doc = yaml.safe_load(f)
        prices = load_prices(args.prices)
        if args.traces:
            rep = calibrate(doc, load_spans(args.traces), prices)
            doc = rep.doc
        wf = from_dict(doc)
        res = simulate(wf, prices, runs=args.runs, seed=args.seed)
    except (SpecError, KeyError, OSError, ValueError, yaml.YAMLError) as e:
        return _fail(e)
    guessed = _estimated(wf.root)

    cost, lat = summarize(res.costs), summarize(res.latencies)
    failures = []
    if args.max_cost is not None and cost["p95"] > args.max_cost:
        failures.append(f"p95 cost ${cost['p95']:.4f} exceeds budget ${args.max_cost:.4f}")
    if args.max_p95_ms is not None and lat["p95"] > args.max_p95_ms:
        failures.append(f"p95 latency {lat['p95']:.0f} ms exceeds budget {args.max_p95_ms:.0f} ms")
    monthly = cost["mean"] * args.volume if args.volume else None

    if args.json:
        print(json.dumps({
            "workflow": wf.name, "runs": res.runs,
            "cost_usd": cost, "latency_ms": lat,
            "monthly_cost_usd": monthly,
            "steps": {k: {"mean_cost_usd": v.cost, "mean_latency_ms": v.latency} for k, v in res.steps.items()},
            "failures": failures,
            "estimated": guessed,
            **({"calibration": {"measured": rep.lines, "warnings": rep.warnings}} if rep else {}),
        }, indent=2))
    else:
        print(f"{wf.name}: {res.runs} simulated runs\n")
        print(f"{'':10}{'mean':>12}{'p50':>12}{'p95':>12}{'p99':>12}")
        print(f"{'cost USD':10}" + "".join(f"{cost[k]:>12.4f}" for k in ("mean", "p50", "p95", "p99")))
        print(f"{'latency s':10}" + "".join(f"{lat[k] / 1000:>12.2f}" for k in ("mean", "p50", "p95", "p99")))
        if monthly is not None:
            print(f"\nProjected at {args.volume:,} runs/month: ${monthly:,.2f} (mean)")
        total = sum(s.cost for s in res.steps.values()) or 1.0
        print(f"\n{'step':32}{'cost USD':>12}{'% cost':>9}{'time s':>9}")
        for name, s in sorted(res.steps.items(), key=lambda kv: -kv[1].cost):
            print(f"{name[:31]:32}{s.cost:>12.5f}{s.cost / total * 100:>8.1f}%{s.latency / 1000:>9.2f}")
        print("\nStep cost and time are averages per workflow run (0 for runs where the step didn't execute). Parallel steps overlap, so times don't sum to total latency.")
        if rep:
            print()
            _report(rep, sys.stdout)
        if guessed:
            print("\nNot measured (placeholders, not real numbers):")
            for g in guessed:
                print(f"  {g}")
        for f in failures:
            print(f"\nFAIL: {f}")
        if failures and not os.environ.get("FLOWCAST_NO_HINT"):
            print("\nOver budget? Send us the spec and we'll say how to bring it under: "
                  "https://dwayo.ai/engineering-resources/flowcast/ (set FLOWCAST_NO_HINT=1 to hide this)", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
