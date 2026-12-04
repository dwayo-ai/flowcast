import json
import textwrap
from pathlib import Path

import pytest
import yaml

from flowcast import from_dict, load_prices, simulate
from flowcast.cli import main
from flowcast.scan import ScanError, scan

EXAMPLE = Path(__file__).parent.parent / "examples" / "agent_app.py"


def scan_src(tmp_path, src, **kw):
    f = tmp_path / "app.py"
    f.write_text(textwrap.dedent(src))
    return scan(str(f), **kw)


def leaves(step):
    if step["type"] in ("llm", "tool"):
        yield step
    for k in step.get("steps", []) + step.get("options", []):
        yield from leaves(k)


def test_example_app_structure_and_prompt_counts():
    spec, notes = scan(str(EXAMPLE))
    assert spec["name"] == "handle"
    par, branch, = spec["steps"]
    assert par["type"] == "parallel" and {s["type"] for s in par["steps"]} == {"llm", "tool"}
    # `if intent == "bug": return agent_loop()` -> the rest of the function is the other option
    assert branch["type"] == "branch" and "p" in branch["estimated"]
    loop = branch["options"][0]
    assert loop["type"] == "loop" and loop["iterations"] == {"min": 1, "max": 3}  # 3 tools, but `break` exits early
    classify = par["steps"][0]
    assert classify["model"] == "gpt-4o-mini" and classify["output_tokens"] == 10  # max_tokens, resolved through MODEL
    assert classify["input_tokens"] > 10  # template text counted
    assert "output_tokens" in classify["estimated"]
    assert any("floor" in n for n in notes)


def test_scanned_spec_loads_and_simulates():
    spec, _ = scan(str(EXAMPLE))
    res = simulate(from_dict(spec), load_prices(), runs=200, seed=0)
    assert sum(res.costs) > 0


def test_retry_loop_becomes_retries_not_repeats(tmp_path):
    spec, _ = scan_src(tmp_path, """
        import requests
        def run():
            for attempt in range(3):
                try:
                    return requests.get("http://x")
                except Exception:
                    pass
    """)
    (tool,) = spec["steps"]
    assert tool["type"] == "tool" and tool["retries"] == 2 and "failure_rate" in tool["estimated"]


def test_decorator_retry_and_exact_loop(tmp_path):
    spec, _ = scan_src(tmp_path, """
        from tenacity import retry, stop_after_attempt
        import requests

        @retry(stop=stop_after_attempt(4))
        def fetch(u):
            return requests.get(u)

        def run():
            for u in ["a", "b"]:
                fetch(u)
    """, function="run")
    (loop,) = spec["steps"]
    assert loop["iterations"] == 2 and "estimated" not in loop
    assert loop["steps"][0]["retries"] == 3


def test_gather_over_data_dependent_list_fans_out(tmp_path):
    spec, notes = scan_src(tmp_path, """
        import asyncio, requests
        def one(x): return requests.get(x)
        async def run(items):
            return await asyncio.gather(*[asyncio.to_thread(one, i) for i in items])
    """, function="run")
    (par,) = spec["steps"]
    assert par["type"] == "parallel" and len(par["steps"]) == 3
    assert any("data-dependent" in n for n in notes)


def test_non_literal_model_is_flagged_and_fails_loudly(tmp_path):
    spec, notes = scan_src(tmp_path, """
        def run(client, m):
            return client.chat.completions.create(model=m, messages=[{"role": "user", "content": "hi"}])
    """)
    assert spec["steps"][0]["model"] == "UNKNOWN" and any("model is not a literal" in n for n in notes)
    with pytest.raises(KeyError, match="unknown model"):
        simulate(from_dict(spec), load_prices(), runs=1)


def test_dated_model_ids_resolve_to_a_price(tmp_path):
    spec, _ = scan_src(tmp_path, """
        def run(client):
            return client.chat.completions.create(model="gpt-4o-2024-08-06", messages="hi")
    """)
    assert simulate(from_dict(spec), load_prices(), runs=3).costs[0] > 0


def test_several_entry_points_need_a_choice(tmp_path):
    with pytest.raises(ScanError, match="several entry points"):
        scan_src(tmp_path, """
            import requests
            def a(): requests.get("x")
            def b(): requests.get("y")
        """)


def test_scan_cli_writes_yaml_with_header(tmp_path, capsys):
    out = tmp_path / "w.yaml"
    assert main(["scan", str(EXAMPLE), "-o", str(out)]) == 0
    assert out.read_text().startswith("# Drafted by `flowcast scan")
    assert yaml.safe_load(out.read_text())["name"] == "handle"
    assert "note:" in capsys.readouterr().err
    assert main(["scan", str(tmp_path / "missing.py")]) == 2


def test_forecast_lists_values_that_are_still_placeholders(tmp_path, capsys):
    out = tmp_path / "w.yaml"
    main(["scan", str(EXAMPLE), "-o", str(out)])
    capsys.readouterr()
    assert main([str(out), "--json"]) == 0
    est = json.loads(capsys.readouterr().out)["estimated"]
    assert any(e.startswith("classify@") and "output_tokens" in e for e in est)
