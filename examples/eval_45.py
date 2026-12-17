"""Run deterministic TIGER evaluation and, optionally, six real DeepSeek checks."""

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from tiger_agent_workflow import REJECTION_ANSWER, build_workflow

from retrieval_graph.hybrid_retrieval import (
    EMBEDDING_MODEL,
    MIN_BM25_SCORE,
    MIN_DENSE_COSINE,
    HybridKnowledgeStore,
)
from retrieval_graph.knowledge_sources import iter_sources
from retrieval_graph.local_retrieval import FastEmbedEncoder

EXAMPLES = Path(__file__).resolve().parent
DATASET = EXAMPLES / "knowledge_retrieval_eval_45.json"
STORE = EXAMPLES.parent / ".rag_store"
LIVE_FILE = STORE / "eval_45_live.json"
REPORT = STORE / "eval_45_final.json"
LIVE_IDS = ("log-01", "log-02", "log-03", "log-04", "hybrid-01", "hybrid-02")
INTENTS = ("log_only", "doc_only", "hybrid", "out_of_domain")


def write_json(path, obj):
    """Publish complete JSON even if a later case or run fails."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_cases():
    """Require a strict extension of the original benchmark with fixed eligibility."""
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    original = json.loads((EXAMPLES / "knowledge_retrieval_eval.json").read_text(encoding="utf-8"))
    if len(original) != 25 or len(cases) != 45 or len({c["id"] for c in cases}) != 45:
        raise ValueError("Expected 25 original and 20 additional unique cases")
    if len({c["question"].strip() for c in cases}) != 45:
        raise ValueError("Duplicate questions")
    for old, case in zip(original, cases[:25], strict=True):
        if any(case[k] != v for k, v in old.items()):
            raise ValueError(f"Changed original case {old['id']}")
    for case in cases:
        intent = case["expected_intent"]
        if intent not in INTENTS or ("target" in case) != (intent in ("doc_only", "hybrid")):
            raise ValueError(f"Missing or unexpected evidence target for {case['id']}")
        if bool(case.get("comparisons")) != (case["id"] in LIVE_IDS):
            raise ValueError(f"Incorrect comparison coverage for {case['id']}")
    return cases


def fingerprints(store_dir=STORE):
    """Identify the exact inputs used by both the offline and live runs."""
    files = [
        DATASET, store_dir / "index.sqlite3", EXAMPLES / "metrics_tool.py",
        EXAMPLES / "local_retrieval_demo.py", EXAMPLES / "deepseek_model.py",
        *sorted(EXAMPLES.glob("tiger_agent_*.py")),
        *sorted((EXAMPLES / "runs" / "tiger").glob("*.json")),
        EXAMPLES.parent / "src/retrieval_graph/hybrid_retrieval.py",
        EXAMPLES.parent / "src/retrieval_graph/local_retrieval.py",
    ]
    return {p.relative_to(EXAMPLES.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def matches(doc, target):
    """Check the exact implementation, protocol chunk or page and evidence span."""
    def flat(text):
        return "".join(text.casefold().split())

    return all(
        flat(value) in flat(doc.page_content) if key == "contains" else doc.metadata.get(key) == value
        for key, value in target.items()
    )


class Usage(BaseCallbackHandler):
    """Collect provider usage, without raw messages, private reasoning or keys."""

    def __init__(self):
        """Start a fresh usage log for this question."""
        self.calls = []

    def on_llm_end(self, response, **kwargs):
        """Record only the returned model, tools and usage totals."""
        msg = response.generations[0][0].message
        usage = msg.usage_metadata or {}
        self.calls.append({
            "model": msg.response_metadata.get("model_name"),
            "tools": [c["name"] for c in msg.tool_calls],
            **{k: usage.get(k) for k in ("input_tokens", "output_tokens", "total_tokens")},
        })


def run_graph(case, model, store, *, live):
    """Capture actual nodes, tool results, retrieval ranks and graph output."""
    usage = Usage()
    graph = build_workflow(model_factory=lambda: model, retrieve=store.retrieve)
    state, nodes = {}, []
    started = time.perf_counter()
    for event in graph.stream(
        {"question": case["question"]}, config={"callbacks": [usage]}, stream_mode="updates",
    ):
        for node, update in event.items():
            nodes.append(node)
            state.update(update)
    target = case.get("target")
    hits = [
        {"rank": rank, **doc.metadata, "target_match": matches(doc, target) if target else None}
        for rank, doc in enumerate(state["doc_context"], 1)
    ]
    rank = next((hit["rank"] for hit in hits if hit["target_match"]), None)
    calls = []
    for record in state["log_context"]:
        result = record["result"]
        if record["tool"] == "get_run_metrics":
            result = {k: result[k] for k in ("run_id", "source", "stage", "error") if k in result}
        calls.append({**record, "result": result})
    return {
        "id": case["id"], "question": case["question"], "intent": state["intent"],
        "nodes": nodes, "rejected": state["rejected"],
        "max_dense_cosine": state["max_dense_cosine"], "max_bm25_score": state["max_bm25_score"],
        "hits": hits, "target_rank": rank, "tool_calls": calls,
        "answer": state["answer"] if live or state["rejected"] or case.get("comparisons") else None,
        "citations": state["citations"] if live else [],
        "model_calls": usage.calls, "seconds": round(time.perf_counter() - started, 3),
    }


def run_live(cases, store, inputs):
    """Run only the six explicit comparison questions with the production model."""
    from local_retrieval_demo import load_deepseek_api_key, make_deepseek_model

    key = load_deepseek_api_key()
    if not key:
        raise RuntimeError("DeepSeek credential unavailable")
    model = make_deepseek_model(key)
    selected = {case["id"]: case for case in cases if case["id"] in LIVE_IDS}
    data = {"inputs": inputs, "started_utc": datetime.now(UTC).isoformat(), "cases": []}
    if LIVE_FILE.is_file():
        previous = json.loads(LIVE_FILE.read_text(encoding="utf-8"))
        if previous["inputs"] == inputs:
            data = previous
    completed = {row["id"] for row in data["cases"]}
    for case_id in LIVE_IDS:
        if case_id in completed:
            continue
        print(f"DeepSeek {case_id} ...", flush=True)  # noqa: T201
        try:
            row = run_graph(selected[case_id], model, store, live=True)
        except Exception as exc:
            print(case_id, type(exc).__name__, getattr(exc, "status_code", ""), flush=True)  # noqa: T201
            continue
        data["cases"].append(row)
        write_json(LIVE_FILE, data)
        print(case_id, row["nodes"], [c["tool"] for c in row["tool_calls"]],  # noqa: T201
              sum(c["total_tokens"] or 0 for c in row["model_calls"]), flush=True)
    if len(data["cases"]) != len(LIVE_IDS):
        raise RuntimeError("Incomplete DeepSeek run. Completed cases have been saved.")


class OfflineProbe:
    """Replay only tool inputs. Never supply expected numbers, hits or prose to the graph."""

    def __init__(self, case):
        """Prepare only the requests needed to replay this case."""
        self.requests = []
        self.bound = []
        self.generations = 0
        for spec in case.get("comparisons", []):
            args = {k: spec[k] for k in ("run_id_a", "run_id_b", "step")}
            args["metric_name"] = f"{spec['split']}.{spec['metric_name']}"
            self.requests.append(("compare_runs", args))
        # The original mixed cases concern one training history or two different stages.
        if case["id"] in ("holdout-01", "holdout-02"):
            self.requests.append(("get_run_metrics", {"run_id": "run_tiger_10k", "include_history": True}))
        if case["id"] == "holdout-03":
            for run_id in ("run_tiger_rq_adamw", "run_tiger_codes"):
                self.requests.append(("get_run_metrics", {"run_id": run_id}))

    def bind_tools(self, tools):
        """Offer fixture requests one round at a time through the production tool binding."""
        self.bound = [tool.name for tool in tools]
        requests = iter(self.requests)

        def plan(messages):
            request = next(requests, None)
            if not request:
                return AIMessage(content="")
            name, args = request
            if name not in self.bound:
                raise ValueError(f"Tool {name} was unavailable for the replay")
            return AIMessage(content="", tool_calls=[{"id": f"local-{len(messages)}", "name": name, "args": args}])

        return RunnableLambda(plan)

    def invoke(self, messages):
        """Leave generation empty so the probe cannot supply facts or citations."""
        # The production response formatter still renders compare_runs and its log citations.
        self.generations += 1
        return AIMessage(content="")


def check_comparison(spec, calls, answer):
    """Match one required comparison by direction, split, metric and step, not call order."""
    identity = ("run_id_a", "run_id_b", "step", "split", "metric_name")
    requested = {k: spec[k] for k in identity}
    candidates = [
        c["result"] for c in calls if c["tool"] == "compare_runs" and "error" not in c["result"]
        and all(c["result"].get(k) == v for k, v in requested.items())
    ]
    if not candidates:
        return {"request": requested, "numeric_correct": False, "rendered": False, "errors": ["missing_call"]}
    result = candidates[-1]
    errors, tags = [], []
    for side in ("a", "b"):
        expected, actual = spec[side], result[side]
        if Decimal(str(actual["value"])) != Decimal(expected["value"]):
            errors.append(side + ".value")
        for field in ("epoch", "optimizer_steps", "source", "lines"):
            if expected[field] != actual[field]:
                errors.append(f"{side}.{field}")
        step = expected["optimizer_steps"]
        location = step if step is not None else f"epoch{expected['epoch']}"
        tags.append(f"[{spec['run_id_' + side]}:{location}]")
    values = [spec["a"]["value"], spec["b"]["value"], spec["abs_diff_text"]]
    printed = tags.copy()
    for key in ("abs_diff", "ratio", "rel_increase_pct"):
        text = spec[key + "_text"]
        number = float(text.rstrip("x%")) if text is not None else None
        if result[key + "_text"] != text or result[key] != number:
            errors.append(key)
    if spec["ratio_text"] is None:
        if not result.get("ratio_unavailable_reason"):
            errors.append("zero_guard")
        printed.append("无法计算倍数和相对增幅")
    else:
        values.extend([spec["ratio_text"], spec["rel_increase_pct_text"]])
    printed.extend(f"`{v}`" for v in values)
    # Each comparison must be complete in one block, even for multiple steps in the same answer.
    rendered = any(all(s in block for s in printed) for block in answer.split("\n\n"))
    return {"request": requested, "numeric_correct": not errors, "errors": errors,
            "rendered": rendered, "required_citations": tags}


def grade(case, row, *, live=False):
    """Score eligibility from frozen labels. A missed route never removes a question."""
    expected = case["expected_intent"]
    rank = row["target_rank"]
    row["intent_correct"] = expected == row["intent"]
    row["hit_at_3"] = (rank is not None and rank <= 3) if "target" in case else None
    row["hit_at_5"] = (rank is not None and rank <= 5) if "target" in case else None
    row["ood_rejected"] = None
    row["ood_false_recall"] = None
    if expected == "out_of_domain":
        row["ood_rejected"] = row["rejected"] and row["answer"] == REJECTION_ANSWER
        row["ood_false_recall"] = bool(row["hits"])
        row["rejection_stage"] = (
            "accepted" if not row["ood_rejected"] else "gate" if "rag_node" in row["nodes"] else "router"
        )
    checks = [
        check_comparison(spec, row["tool_calls"], row["answer"] or "")
        for spec in case.get("comparisons", [])
    ]
    row["comparison_checks"] = checks
    row["comparison_correct"] = all(c["numeric_correct"] for c in checks) if checks else None
    if live:
        middle = ["log_tool_node", "rag_node"] if expected == "hybrid" else ["log_tool_node"]
        nodes = row["nodes"]
        target_cited = any(
            hit["target_match"] and hit["citation"] in row["answer"] for hit in row["hits"]
        ) if "target" in case else None
        row["e2e_checks"] = {
            "model_observed": bool(row["model_calls"]),
            "route": row["intent_correct"] and nodes[0] == "router_node" and nodes[-1] == "respond_node"
            and sorted(nodes[1:-1]) == middle,
            "answered": not row["rejected"] and bool(row["answer"]),
            "required_numbers": row["comparison_correct"] and all(c["rendered"] for c in checks),
            "target_cited": target_cited,
        }
        row["e2e_pass"] = all(v for v in row["e2e_checks"].values() if v is not None)
    return row


def metric(values):
    """Report an explicit numerator and denominator, ignoring only ineligible cases."""
    eligible = [v for v in values if v is not None]
    return {
        "correct": sum(eligible), "total": len(eligible),
        "percent": round(100 * sum(eligible) / len(eligible), 2) if eligible else None,
    }


def summarize(rows):
    """Separate question accuracy, comparison-level accuracy and false recalls."""
    scores = {
        "intent_accuracy": metric(r["intent_correct"] for r in rows),
        "hit_at_3": metric(r["hit_at_3"] for r in rows),
        "hit_at_5": metric(r["hit_at_5"] for r in rows),
        "compare_runs_accuracy": metric(r["comparison_correct"] for r in rows),
        "comparison_pairs": metric(c["numeric_correct"] for r in rows for c in r["comparison_checks"]),
        "ood_rejection_accuracy": metric(r["ood_rejected"] for r in rows),
        "ood_false_recall_rate": metric(r["ood_false_recall"] for r in rows),
    }
    fp = scores["ood_false_recall_rate"]
    fp["false_recalls"] = fp.pop("correct")
    return scores


def build_report(cases, store, inputs, live_data=None):
    """Run every question through the original StateGraph without external generation."""
    live_rows = {r["id"]: r for r in live_data["cases"]} if live_data else {}
    if live_data and (inputs != live_data["inputs"] or set(live_rows) != set(LIVE_IDS)):
        raise ValueError("The live trace is incomplete or the input fingerprints differ")
    rows = []
    for case in cases:
        probe = OfflineProbe(case)
        row = run_graph(case, probe, store, live=False)
        row.update(split=case["split"], expected_intent=case["expected_intent"], target=case.get("target"),
                   expected_comparisons=case.get("comparisons", []), bound_tools=probe.bound,
                   offline_generation_probes=probe.generations)
        grade(case, row)
        if case["id"] in live_rows:
            live = live_rows[case["id"]]
            if case["question"] != live["question"]:
                raise ValueError("Different live question")
            row["live"] = grade(case, live, live=True)
        rows.append(row)

    summary = summarize(rows)
    summary["by_intent"] = {
        intent: metric(r["intent_correct"] for r in rows if r["expected_intent"] == intent)
        for intent in INTENTS
    }
    summary["confusion_matrix"] = {}
    for intent in INTENTS:
        counts = Counter(r["intent"] for r in rows if r["expected_intent"] == intent)
        summary["confusion_matrix"][intent] = {predicted: counts[predicted] for predicted in INTENTS}
    summary["hit_at_3_by_source"] = {
        source: metric(r["hit_at_3"] for r in rows if r["target"] and r["target"]["source_type"] == source)
        for source in ("note", "code", "paper", "recbole")
    }
    summary["ood_outcomes"] = dict(Counter(r["rejection_stage"] for r in rows if "rejection_stage" in r))
    summary["misses"] = {
        key: [r["id"] for r in rows if r[key] is False]
        for key in ("intent_correct", "hit_at_3", "comparison_correct", "ood_rejected")
    }
    summary["original_25"] = summarize(rows[:25])
    summary[f"additional_{len(rows) - 25}"] = summarize(rows[25:])
    if live_data:
        live = list(live_rows.values())
        calls = [m for r in live for m in r["model_calls"]]
        summary["live"] = {
            "started_utc": live_data["started_utc"],
            "models": sorted({c["model"] for c in calls}),
            "e2e": metric(r["e2e_pass"] for r in live),
            "answer_numbers_and_log_citations": metric(r["e2e_checks"]["required_numbers"] for r in live),
            "hybrid_citation": metric(r["e2e_checks"]["target_cited"] for r in live),
            "intent_accuracy": metric(r["intent_correct"] for r in live),
            "comparison_pairs": metric(c["numeric_correct"] for r in live for c in r["comparison_checks"]),
            "model_calls": len(calls),
            "tokens": sum(c["total_tokens"] for c in calls),
            "tools": dict(Counter(c["tool"] for r in live for c in r["tool_calls"])),
            "failures": {r["id"]: [k for k,v in r["e2e_checks"].items() if v is False]
                         for r in live if not r["e2e_pass"]},
        }
    return {
        "generated_utc": datetime.now(UTC).isoformat(), "dataset": DATASET.name,
        "question_count": len(rows), "input_sha256": inputs,
        "retrieval": {"model": EMBEDDING_MODEL, "min_dense_cosine": MIN_DENSE_COSINE,
                      "min_bm25_score": MIN_BM25_SCORE, "reject_when": "both_below_threshold"},
        "method": {
            "offline": "原始 StateGraph、ToolNode 和本地混合检索。固定工具请求，生成端留空，仅保留确定性输出，不评价离线自然语言。",
            "intent": "全量题的 router_node 原始意图。后续门控不改变路由计分。",
            "hit_at_3": "仅含预标注目标的文档题和复合题。前三片中至少一片匹配所有目标字段。论文页和章节另核文本锚点。",
            "compare_runs": "固定原始日志取值和位置，独立计算差值、倍数及增幅，核对格式、零基准和溯源。题内全部正确才计通过。",
            "ood": "域外题以标准拒答计成功。误召回为域外题实际返回非空检索切片。两项分母均为全部域外题。",
            "live": "真实模型仅接收问题及运行时证据。另核节点、目标数值及日志引用。复合题还须引用指定目标，未评价所有生成文字。",
        },
        "summary": summary, "cases": rows,
    }


def bundled_cases(cases):
    """Select by labeled source before scoring, independent of retrieval outcomes."""
    return [case for case in cases if case.get("target", {}).get("source_type") not in {"paper", "code"}]


def main():
    """Run offline by default. Reuse verified live traces without further API calls."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live-six", action="store_true", help="Call DeepSeek for missing live checks only")
    mode.add_argument("--bundled", action="store_true", help="Index bundled notes and RecBole docs and score 37 cases")
    args = parser.parse_args()
    os.environ.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
    cases = load_cases()
    if args.bundled:
        directory = STORE / "bundled"
        store = HybridKnowledgeStore(directory, FastEmbedEncoder(EMBEDDING_MODEL))
        sources = iter_sources(EXAMPLES.parent / "knowledge_base", None)
        store.sync(source for source in sources if source.source_type in {"note", "recbole"})
        report = build_report(bundled_cases(cases), store, fingerprints(directory))
        write_json(directory / "report.json", report)
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))  # noqa: T201
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    if not (STORE / "index.sqlite3").is_file():
        parser.error("The local knowledge index must exist before evaluation")
    store = HybridKnowledgeStore(STORE, FastEmbedEncoder(EMBEDDING_MODEL))
    inputs = fingerprints()
    if args.live_six:
        run_live(cases, store, inputs)
    live_data = None
    if LIVE_FILE.is_file():
        cached = json.loads(LIVE_FILE.read_text(encoding="utf-8"))
        if cached["inputs"] == inputs and {r["id"] for r in cached["cases"]} == set(LIVE_IDS):
            live_data = cached
    report = build_report(cases, store, inputs, live_data)
    write_json(REPORT, report)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
