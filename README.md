# flowcast

Forecast the cost and latency of an AI workflow before you deploy it. Open source (MIT), maintained by [Dwayo AI](https://dwayo.ai).

Describe your workflow in YAML (LLM calls, tool calls, branches, loops, parallel steps, retries). flowcast runs a Monte Carlo simulation and reports mean, p50, p95 and p99 for cost per run and end-to-end latency, plus a per-step cost breakdown and optional monthly projection. It can fail a CI job when a budget is exceeded.

```
$ flowcast examples/support-agent.yaml --volume 100000 --max-p95-ms 15000

                  mean         p50         p95         p99
cost USD        0.0294      0.0171      0.0828      0.0954
latency s        10.17        6.96       25.04       28.50

Projected at 100,000 runs/month: $2,944.68 (mean)
...
FAIL: p95 latency 25042 ms exceeds budget 15000 ms
```

## Install

```
pip install flowcast-ai   # the command and the import are both `flowcast`
pip install -e .          # from a clone
pip install -e ".[dev]"   # plus pytest
```

## Real numbers, not guesses

Hand-typed token counts and latencies are the weak point of any forecast. flowcast can take them from your code and your traffic instead, in three steps:

```
flowcast scan app/agent.py -o workflow.yaml        # 1. structure and prompt sizes, from the source
python app/agent.py                                # 2. run real traffic with flowcast.trace on
flowcast calibrate workflow.yaml flowcast-trace.jsonl -o workflow.yaml   # 3. measured numbers
flowcast workflow.yaml --volume 100000
```

**1. `flowcast scan`** reads Python source (a file or a directory) and drafts the spec: which models are called, which calls are in loops, branches, `asyncio.gather` or retries, and how many tokens the prompt templates hold. Helper functions are followed by name, across files. Loop counts such as `range(3)` or a literal list are exact. What code can't tell you is marked under each step's `estimated`: output length, tool latency, branch odds, data-dependent loop counts, failure rate. Prompt tokens are a floor when the prompt has `{placeholders}`; install `flowcast-ai[tokens]` for exact counts of the template text.

**2. `flowcast.trace`** records real runs as JSONL spans.

```python
from flowcast import trace
trace.patch()                  # auto-record openai / anthropic / requests / httpx calls

with trace.run():              # one workflow run
    await handle(message)
```

Auto-recorded spans are named `<function>@L<line>`, the same names `scan` gives its steps, so no mapping is needed. For anything else use `with trace.span("name", type="tool"):` or `@trace.traced("name")`. Spans go to `$FLOWCAST_TRACE` (default `flowcast-trace.jsonl`). Any tracer that can emit one JSON object per line with `name`, `run_id`, `input_tokens`, `output_tokens`, `latency_ms`, `error` (and `attempt` for retries) works; OpenTelemetry GenAI attribute names are accepted too.

**3. `flowcast calibrate`** matches spans to steps by name and replaces the numbers with what it measured:

| step | measured |
|---|---|
| `llm` | mean input/output tokens, token spread, failure rate, retries seen, time to first token and tokens/s (fitted from latency vs output length) |
| `tool` | mean latency, spread, cost if the spans carry it, failure rate |
| `loop` | the observed distribution of iteration counts per run |
| `branch` | how often each option actually ran |

It prints what it measured and warns about steps with no data, under 30 samples, or names that matched nothing. Anything it couldn't measure keeps its old value and stays under `estimated`. `flowcast workflow.yaml --traces trace.jsonl` does the same in memory without writing a file, and every forecast ends with the list of numbers that are still placeholders.

## Spec

```yaml
name: support-agent
steps:
  - type: llm
    name: classify-intent
    model: gpt-4o-mini
    input_tokens: 600       # mean per call
    output_tokens: 20
    variance: 0.25          # optional, lognormal sigma (default 0.25)
    retries: 1              # optional
    failure_rate: 0.03      # optional, chance each attempt fails
  - type: parallel
    steps:
      - { type: tool, name: crm, latency_ms: 350 }
      - { type: tool, name: search, latency_ms: 180, cost_usd: 0.0002 }
  - type: branch
    options:
      - { p: 0.7, type: llm, ... }
      - { p: 0.3, type: loop, iterations: { min: 2, max: 5 }, steps: [ ... ] }
```

| type | meaning |
|---|---|
| `llm` | One model call. Cost = tokens x price. Latency = time to first token + output tokens / tokens per second. |
| `tool` | Non-LLM call with `latency_ms` and optional `cost_usd`. |
| `sequence` | Children run in order (the top-level `steps` list is one). |
| `parallel` | Children run together: costs add, latency is the slowest child. |
| `loop` | Children repeat `iterations` times: an int, `{min, max}` drawn uniformly, or `{dist: {count: weight}}` (what `calibrate` writes). |
| `branch` | One option runs, chosen by `p` (must sum to 1). |

Failed attempts are billed and take full time, so retries show up in both cost and latency.

Any step may carry `estimated: [field, ...]`, naming values that are placeholders rather than measured. flowcast ignores it when simulating and reports it after the forecast.

An `llm` step can override any default with `price_input`, `price_output` (USD per 1M tokens), `ttft_ms` and `tps`.

## Prices

`src/flowcast/prices.json` holds illustrative defaults dated 2026-12-05. **Provider prices and speeds change; check them against the provider's pricing page** and pass your own file with `--prices my-prices.json` (same shape as the bundled one). Measured `ttft_ms` and `tps` from your own traffic will beat any default.

## CI

```
flowcast workflow.yaml --max-cost 0.05 --max-p95-ms 8000
```

Exits 1 if p95 cost per run or p95 latency exceeds the budget, 2 on a spec or price-file error. Add `--json` for machine-readable output.

## Python API

```python
from flowcast import load_prices, simulate, summarize
from flowcast.spec import load

res = simulate(load("workflow.yaml"), load_prices(), runs=5000, seed=0)
print(summarize(res.costs)["p95"])
```

## Limits

- It forecasts from the numbers in the spec. Wrong numbers in, wrong forecast out: calibrate from traces, and read the "Not measured" list at the end of each forecast. Traces only reflect the traffic you recorded, so calibrate on traffic that looks like production.
- `scan` is static and Python-only. It follows calls by name (not through dynamic dispatch, callbacks or other languages), treats `if c: return ...` as "the rest runs otherwise", and ignores calls it can't recognise. Review its output. Streaming responses carry no token counts, so `trace` can't calibrate their tokens.
- Calibration fits one set of numbers per step name. A helper called from two places shares one entry, and a loop that grows its context each iteration is averaged. Loops nested inside loops are not calibrated.
- Model: lognormal token and latency jitter, independent per step. It doesn't model rate limits, queueing, cold starts, prompt caching discounts, or correlated slowdowns.
- Step costs and times are per-run averages across the simulation.

## Development

```
pytest
```

## Related from Dwayo AI

- [LLM Cost Calculator](https://dwayo.ai/engineering-resources/llm-cost-calculator/): a quick browser estimate for a single model call, when you don't need a full workflow model.
- [Engineering Resources](https://dwayo.ai/engineering-resources/): free tools for teams taking AI to production.
- [AI ROI Framework](https://dwayo.ai/roi-framework/): turn a cost forecast into a payback case before you commit budget.
- [AI Production Readiness Audit](https://dwayo.ai/services/ai-readiness-assessment/): scope and cost of getting a workflow production-ready.
- [LLMOps and AgentOps](https://dwayo.ai/services/llmops/): monitoring, evaluation and cost control once the workflow is live.

If your forecast shows a workflow won't fit its budget or latency target, send us the spec and we'll tell you how we would bring cost or latency under budget. See the [flowcast page](https://dwayo.ai/engineering-resources/flowcast/) or [book a call](https://meetings-na2.hubspot.com/devji/ai-discovery).

## License

MIT
