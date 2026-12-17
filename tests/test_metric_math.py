import json
import sys
from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def compare_runs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    return import_module("metrics_tool").compare_runs


def test_offline_cli(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    cli = import_module("metrics_tool")
    monkeypatch.setattr(sys, "argv", ["metrics_tool.py", "run_tiger_20k", "run_tiger_10k", "--step", "9766"])
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["ratio_text"] == "4.36x"
    assert result["step"] == 9766

    monkeypatch.setattr(sys, "argv", ["metrics_tool.py", "run_a", "run_b", "--metric", "unknown"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "unknown" in capsys.readouterr().err


def test_compare_real_tiger_at_step_9766(compare_runs):
    result = compare_runs.invoke({
        "run_id_a": "run_tiger_20k",
        "run_id_b": "run_tiger_10k",
        "metric_name": "NDCG@20",
        "step": 9766,
    })

    assert result["split"] == "validation"
    assert result["a"]["optimizer_steps"] == result["b"]["optimizer_steps"] == 9766
    assert result["a"]["value"] == 0.008409365437037507
    assert result["b"]["value"] == 0.03665299357270798
    assert 155 in result["a"]["lines"]
    assert 170 in result["b"]["lines"]
    assert result["abs_diff"] == pytest.approx(0.028243628135670473)
    assert result["abs_diff_text"] == "0.028243628135670473"
    assert result["ratio"] == 4.36
    assert result["ratio_text"] == "4.36x"
    assert result["rel_increase_pct"] == 335.86
    assert result["rel_increase_pct_text"] == "335.86%"


def test_compare_tiger_best_validation_when_step_is_omitted(compare_runs):
    result = compare_runs.invoke({
        "run_id_a": "run_tiger_20k",
        "run_id_b": "run_tiger_10k",
        "metric_name": "validation.NDCG@20",
    })

    assert result["a"]["optimizer_steps"] == 17990
    assert result["b"]["optimizer_steps"] == 9766
    assert result["ratio_text"] == "3.56x"


def test_compare_tiger_test_metric_uses_saved_best_checkpoint(compare_runs):
    result = compare_runs.invoke({
        "run_id_a": "run_tiger_20k",
        "run_id_b": "run_tiger_10k",
        "metric_name": "test.Recall@5",
    })

    assert result["split"] == "test"
    assert result["a"]["epoch"] == 35
    assert result["b"]["epoch"] == 19
    assert result["a"]["value"] == 0.007197782729028888
    assert result["b"]["value"] == 0.024310141198273124


def test_compare_rejects_unobserved_step(compare_runs):
    result = compare_runs.invoke({
        "run_id_a": "run_tiger_20k",
        "run_id_b": "run_tiger_10k",
        "metric_name": "NDCG@20",
        "step": 9767,
    })

    assert "9767" in result["error"]
    assert "ratio" not in result
