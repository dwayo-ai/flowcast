import pytest

from flowcast import SpecError, from_dict, load_prices, simulate, summarize

PRICES = {"m": {"input": 1.0, "output": 2.0, "ttft_ms": 100, "tps": 100}}


def llm(**kw):
    return {"type": "llm", "model": "m", "input_tokens": 1000, "output_tokens": 500, "variance": 0, **kw}


def run(steps, runs=2000):
    return simulate(from_dict({"steps": steps}), PRICES, runs=runs, seed=1)


def test_single_llm_is_exact_without_variance():
    r = run([llm()], runs=10)
    assert r.costs[0] == pytest.approx((1000 * 1 + 500 * 2) / 1e6)
    assert r.latencies[0] == pytest.approx(100 + 500 / 100 * 1000)


def test_sequence_adds_and_parallel_takes_max_latency():
    seq = run([llm(), llm()], runs=5)
    par = run([{"type": "parallel", "steps": [llm(), llm(output_tokens=100)]}], runs=5)
    assert seq.latencies[0] == pytest.approx(2 * 5100)
    assert par.latencies[0] == pytest.approx(5100)
    assert par.costs[0] == pytest.approx((1000 + 1000 + 500 * 2 + 100 * 2) / 1e6)


def test_loop_scales_cost():
    r = run([{"type": "loop", "iterations": 3, "steps": [llm()]}], runs=5)
    assert r.costs[0] == pytest.approx(3 * 2000 / 1e6)


def test_branch_follows_probabilities():
    steps = [{"type": "branch", "options": [
        {"p": 0.25, **llm(input_tokens=0, output_tokens=0)},
        {"p": 0.75, "type": "tool", "latency_ms": 10, "cost_usd": 1.0, "variance": 0},
    ]}]
    mean_cost = sum(run(steps, runs=8000).costs) / 8000
    assert mean_cost == pytest.approx(0.75, abs=0.03)


def test_retries_inflate_cost():
    base = run([llm()], runs=10).costs[0]
    r = run([llm(retries=3, failure_rate=0.5)], runs=4000)
    # expected attempts with p=0.5 and 3 retries = 1 + .5 + .25 + .125 = 1.875
    assert sum(r.costs) / 4000 == pytest.approx(base * 1.875, rel=0.05)


def test_variance_preserves_mean_and_widens_tail():
    r = run([llm(variance=0.5)], runs=8000)
    s = summarize(r.costs)
    assert s["mean"] == pytest.approx(2000 / 1e6, rel=0.05)
    assert s["p95"] > s["p50"]


def test_unknown_model_gives_clear_error():
    with pytest.raises(KeyError, match="unknown model"):
        simulate(from_dict({"steps": [llm(model="nope")]}), PRICES, runs=1)


def test_spec_validation():
    with pytest.raises(SpecError, match="sum to"):
        from_dict({"steps": [{"type": "branch", "options": [{"p": 0.5, **llm()}]}]})
    with pytest.raises(SpecError, match="type"):
        from_dict({"steps": [{"type": "magic"}]})
    with pytest.raises(SpecError, match="input_tokens"):
        from_dict({"steps": [{"type": "llm", "model": "m", "output_tokens": 1}]})


def test_bundled_prices_load():
    assert "gpt-4o-mini" in load_prices()
