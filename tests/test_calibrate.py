import json
import math
import random

import pytest
import yaml

from flowcast import from_dict, simulate
from flowcast.calibrate import _normalize, calibrate, load_spans
from flowcast.cli import main

PRICES = {"m": {"input": 1.0, "output": 2.0, "ttft_ms": 100, "tps": 50}}


def ln(rng, mean, sigma):
    return rng.lognormvariate(math.log(mean) - sigma**2 / 2, sigma)


def llm_span(rng, run, name, tin, tout, ttft=200, tps=80, sigma=0.3, **extra):
    o = ln(rng, tout, sigma)
    return {"run_id": run, "name": name, "type": "llm", "model": "m", "input_tokens": ln(rng, tin, sigma),
            "output_tokens": o, "latency_ms": ttft + o / tps * 1000, "error": False, **extra}


SPEC = {"name": "w", "steps": [
    {"type": "llm", "name": "a", "model": "m", "input_tokens": 1, "output_tokens": 1, "estimated": ["input_tokens", "output_tokens"]},
    {"type": "branch", "estimated": ["p"], "options": [
        {"p": 0.5, "type": "loop", "iterations": {"min": 1, "max": 5}, "estimated": ["iterations"], "steps": [
            {"type": "tool", "name": "t", "latency_ms": 1, "estimated": ["latency_ms"]}]},
        {"p": 0.5, "type": "llm", "name": "b", "model": "m", "input_tokens": 1, "output_tokens": 1},
    ]},
]}


def traces(n=600, seed=1):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        out.append(llm_span(rng, i, "a", 1000, 200))
        if rng.random() < 0.3:
            for _ in range(rng.choice([1, 1, 2, 4])):
                out.append({"run_id": i, "name": "t", "type": "tool", "latency_ms": ln(rng, 350, 0.2), "error": False})
        else:
            out.append(llm_span(rng, i, "b", 500, 50))
    return out


def norm(spans):
    return [_normalize(s) for s in spans]


def test_recovers_known_numbers():
    rep = calibrate(SPEC, norm(traces()), PRICES)
    a, branch, = rep.doc["steps"]
    assert a["input_tokens"] == pytest.approx(1000, rel=0.05)
    assert a["output_tokens"] == pytest.approx(200, rel=0.05)
    assert a["variance"] == pytest.approx(0.3, abs=0.04)
    assert a["ttft_ms"] == pytest.approx(200, rel=0.1)
    assert a["tps"] == pytest.approx(80, rel=0.1)
    loop, b = branch["options"]
    assert loop["p"] == pytest.approx(0.3, abs=0.05) and b["p"] == pytest.approx(0.7, abs=0.05)
    assert loop["steps"][0]["latency_ms"] == pytest.approx(350, rel=0.05)
    dist = loop["iterations"]["dist"]
    assert set(dist) == {1, 2, 4} and dist[1] > dist[2]
    assert "estimated" not in rep.doc["steps"][0] and "estimated" not in branch and "estimated" not in loop


def test_input_spec_is_not_mutated_and_result_simulates():
    before = json.dumps(SPEC)
    rep = calibrate(SPEC, norm(traces(100)), PRICES)
    assert json.dumps(SPEC) == before
    res = simulate(from_dict(rep.doc), PRICES, runs=2000, seed=0)
    # a (1000 in, 200 out) always runs: ~ 0.001 + 0.0004 dollars
    assert sum(res.costs) / len(res.costs) > 0.0014


def test_skip_option_probability_comes_from_runs_where_nothing_ran():
    spec = {"steps": [{"type": "branch", "options": [
        {"p": 0.5, "type": "llm", "name": "x", "model": "m", "input_tokens": 1, "output_tokens": 1},
        {"p": 0.5, "type": "tool", "name": "skip@L9.1", "latency_ms": 0},
    ]}]}
    rng = random.Random(0)
    spans = [llm_span(rng, i, "x", 10, 10) for i in range(300) if i % 5 < 2] + \
            [{"run_id": i, "name": "other", "type": "tool", "latency_ms": 1} for i in range(300) if i % 5 >= 2]
    rep = calibrate(spec, norm(spans), PRICES)
    ps = [o["p"] for o in rep.doc["steps"][0]["options"]]
    assert ps == pytest.approx([0.4, 0.6], abs=0.01)


def test_failures_and_retries():
    spec = {"steps": [{"type": "tool", "name": "t", "latency_ms": 1, "failure_rate": 0.0, "estimated": ["failure_rate"]}]}
    spans = []
    for i in range(100):
        fail = i % 4 == 0
        spans.append({"run_id": i, "name": "t", "latency_ms": 10, "error": fail, "attempt": 1})
        if fail:
            spans.append({"run_id": i, "name": "t", "latency_ms": 10, "error": False, "attempt": 2})
    rep = calibrate(spec, norm(spans), PRICES)
    t = rep.doc["steps"][0]
    assert t["retries"] == 1 and t["failure_rate"] == pytest.approx(25 / 125)


def test_unmatched_and_missing_steps_are_reported_not_guessed():
    spec = {"steps": [
        {"type": "tool", "name": "seen", "latency_ms": 5},
        {"type": "tool", "name": "never", "latency_ms": 7, "estimated": ["latency_ms"]},
    ]}
    spans = [{"run_id": i, "name": "seen", "latency_ms": 50} for i in range(40)] + [{"run_id": 0, "name": "ghost", "latency_ms": 1}]
    rep = calibrate(spec, norm(spans), PRICES)
    assert rep.doc["steps"][1]["latency_ms"] == 7 and rep.doc["steps"][1]["estimated"] == ["latency_ms"]
    text = "\n".join(rep.warnings)
    assert "'ghost' matches no step" in text and "no trace data for step 'never'" in text


def test_line_drift_is_matched_when_unambiguous():
    spec = {"steps": [{"type": "tool", "name": "fetch@L43", "latency_ms": 5}]}
    spans = [{"run_id": i, "name": "fetch@L41", "latency_ms": 80} for i in range(40)]
    rep = calibrate(spec, norm(spans), PRICES)
    assert rep.doc["steps"][0]["latency_ms"] == 80
    assert any("same function" in w for w in rep.warnings)


def test_small_samples_warn():
    spans = [{"run_id": i, "name": "t", "latency_ms": 10} for i in range(5)]
    rep = calibrate({"steps": [{"type": "tool", "name": "t", "latency_ms": 1}]}, norm(spans), PRICES)
    assert any("only 5 samples" in w for w in rep.warnings)


def test_otel_style_attribute_names_are_understood():
    s = norm([{"trace_id": "r", "name": "x", "gen_ai.usage.input_tokens": 12, "gen_ai.usage.output_tokens": 3,
               "duration_ms": 9, "gen_ai.request.model": "m", "status": "ERROR"}])[0]
    assert (s["input_tokens"], s["output_tokens"], s["latency_ms"], s["model"], s["run_id"], s["error"]) == (12, 3, 9, "m", "r", True)


def test_cli_calibrate_and_forecast_with_traces(tmp_path, capsys):
    spec, tr = tmp_path / "s.yaml", tmp_path / "t.jsonl"
    spec.write_text(yaml.safe_dump(SPEC))
    tr.write_text("\n".join(json.dumps(s) for s in traces(200)))
    out = tmp_path / "c.yaml"
    prices = tmp_path / "p.json"
    prices.write_text(json.dumps({"models": PRICES}))
    assert main(["calibrate", str(spec), str(tr), "--prices", str(prices), "-o", str(out)]) == 0
    assert "estimated" not in out.read_text().split("\n", 1)[1]
    capsys.readouterr()
    assert main([str(spec), "--traces", str(tr), "--prices", str(prices), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["estimated"] == [] and data["calibration"]["measured"]
    assert main([str(spec), "--traces", str(tmp_path / "nope.jsonl")]) == 2


def test_bad_trace_line_names_the_line(tmp_path):
    f = tmp_path / "t.jsonl"
    f.write_text('{"name": "a"}\nnot json\n')
    with pytest.raises(ValueError, match=r"t.jsonl:2"):
        load_spans(str(f))


def test_loop_without_run_ids_warns_instead_of_guessing():
    spec = {"steps": [{"type": "loop", "iterations": 3, "estimated": ["iterations"],
                       "steps": [{"type": "tool", "name": "t", "latency_ms": 1}]}]}
    rep = calibrate(spec, norm([{"name": "t", "latency_ms": 5}] * 40), PRICES)
    assert rep.doc["steps"][0]["iterations"] == 3 and "iterations" in rep.doc["steps"][0]["estimated"]
    assert any("run_id" in w for w in rep.warnings)
