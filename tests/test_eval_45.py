"""Check the benchmark's labels and scoring independently of retrieval and API calls."""

import json
from decimal import Decimal
from importlib import import_module
from pathlib import Path

import pytest
from langchain_core.documents import Document


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    return import_module("eval_45")


def test_eligibility_and_frozen_numeric_labels(benchmark):
    cases = benchmark.load_cases()
    assert sum("target" in case for case in cases) == 26
    assert sum(case["expected_intent"] == "out_of_domain" for case in cases) == 15
    assert {case["id"] for case in cases if case.get("comparisons")} == set(benchmark.LIVE_IDS)
    comparisons = [spec for case in cases for spec in case.get("comparisons", [])]
    assert len(comparisons) == 9
    for spec in comparisons:
        split, metric = spec["split"], spec["metric_name"]
        for side in ("a", "b"):
            run = spec["run_id_" + side]
            path = benchmark.EXAMPLES / "runs/tiger" / (run + ".json")
            data = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
            history = data["history"]
            if spec["step"] is not None:
                row, = [h for h in history if h.get("optimizer_steps") == spec["step"]]
            elif split == "test":
                row, = [h for h in history if h["epoch"] == data["last_saved_best_checkpoint"]["epoch"]]
            else:
                row = max(history, key=lambda h: h[split][metric])
            assert spec[side] == {
                "epoch": row["epoch"], "optimizer_steps": row.get("optimizer_steps"),
                "value": str(row[split][metric]), "lines": row[split + "_lines"], "source": data["source"],
            }
        a, b = (Decimal(spec[k]["value"]) for k in ("a", "b"))
        assert Decimal(spec["abs_diff_text"]) == abs(a - b)
        if a:
            assert spec["ratio_text"] == f"{b/a:.2f}x"
            assert spec["rel_increase_pct_text"] == f"{(b/a-1)*100:.2f}%"
        else:
            assert spec["ratio_text"] is spec["rel_increase_pct_text"] is None


def test_bundled_subset_only_excludes_external_targets(benchmark):
    cases = benchmark.load_cases()
    subset = benchmark.bundled_cases(cases)
    assert len(subset) == 37
    assert subset[:25] == cases[:25]
    for case in cases:
        if case in subset:
            assert "target" not in case or case["target"]["source_type"] in {"note", "recbole"}
        else:
            assert case["target"]["source_type"] in {"paper", "code"}


def test_same_paper_page_without_answer_is_not_a_hit(benchmark):
    target = next(c["target"] for c in benchmark.load_cases() if c["id"] == "paper-01")
    metadata = {key: val for key, val in target.items() if key != "contains"}
    assert not benchmark.matches(Document(page_content="Unseen items", metadata=metadata), target)
    assert benchmark.matches(Document(page_content="remove5%oftestitems", metadata=metadata), target)


def test_retrieval_cutoff_and_gate_are_independent_of_intent(benchmark):
    row = dict(intent="doc_only", target_rank=4, tool_calls=[], hits=[{}], answer=None)
    docs = benchmark.grade({"expected_intent": "doc_only", "target": {"source_type": "code"}}, row)
    rejected = benchmark.grade({"expected_intent": "out_of_domain"}, {
        **row, "nodes": ["router_node", "rag_node", "respond_node"], "rejected": True,
        "answer": benchmark.REJECTION_ANSWER, "hits": [], "target_rank": None,
    })
    scores = benchmark.summarize([docs, rejected])
    assert scores["intent_accuracy"]["percent"] == 50
    assert scores["hit_at_3"] == {"correct": 0, "total": 1, "percent": 0.0}
    assert scores["hit_at_5"]["percent"] == 100
    assert scores["ood_rejection_accuracy"]["percent"] == 100
    assert scores["ood_false_recall_rate"]["false_recalls"] == 0
    assert rejected["rejection_stage"] == "gate"
    assert scores["compare_runs_accuracy"]["percent"] is None


def test_incomplete_multi_step_and_wrong_numbers_fail(benchmark):
    case = next(c for c in benchmark.load_cases() if c["id"] == "log-01")
    first = case["comparisons"][0]
    bad = {**first, "abs_diff": float(first["abs_diff_text"]), "ratio": 0, "rel_increase_pct": 0}
    row = benchmark.grade(case, {
        "intent": "log_only", "target_rank": None, "answer": "",
        "tool_calls": [{"tool": "compare_runs", "result": bad}],
    })
    checks = row["comparison_checks"]
    assert len(checks) == 3 and "zero_guard" in checks[0]["errors"]
    assert checks[1]["errors"] == ["missing_call"]
    assert not row["comparison_correct"]


def test_retrieved_but_uncited_source_fails_live_check(benchmark):
    case = next(c for c in benchmark.load_cases() if c["id"] == "hybrid-02")
    result = benchmark.grade(case, {
        "intent": "hybrid", "nodes": ["router_node", "rag_node", "log_tool_node", "respond_node"],
        "target_rank": 3, "hits": [{"target_match": True, "citation": "[code: model/main.py:129-134]"}],
        "tool_calls": [], "model_calls": [{}], "rejected": False, "answer": "[note: ranking-metrics.md]",
    }, live=True)
    assert result["hit_at_3"]
    assert result["e2e_checks"]["target_cited"] is False
    assert not result["e2e_pass"]
