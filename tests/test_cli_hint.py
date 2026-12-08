from pathlib import Path

from flowcast.cli import main

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "support-agent.yaml"


def test_hint_on_budget_failure_only(capsys, monkeypatch):
    monkeypatch.delenv("FLOWCAST_NO_HINT", raising=False)
    assert main([str(EXAMPLE), "--max-p95-ms", "1"]) == 1
    assert "dwayo.ai/engineering-resources/flowcast" in capsys.readouterr().err
    assert main([str(EXAMPLE)]) == 0
    assert "dwayo.ai" not in capsys.readouterr().err


def test_hint_is_silent_for_json_and_opt_out(capsys, monkeypatch):
    monkeypatch.delenv("FLOWCAST_NO_HINT", raising=False)
    assert main([str(EXAMPLE), "--max-p95-ms", "1", "--json"]) == 1
    assert capsys.readouterr().err == ""
    monkeypatch.setenv("FLOWCAST_NO_HINT", "1")
    assert main([str(EXAMPLE), "--max-p95-ms", "1"]) == 1
    assert capsys.readouterr().err == ""
