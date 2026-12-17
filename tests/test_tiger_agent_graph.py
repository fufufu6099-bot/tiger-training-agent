import json
import os
import re
import sys
from importlib import import_module
from pathlib import Path
from threading import Barrier

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from retrieval_graph.hybrid_retrieval import (
    EMBEDDING_MODEL,
    HybridKnowledgeStore,
    RetrievalResult,
)
from retrieval_graph.local_retrieval import FastEmbedEncoder

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
TRACE_QUESTIONS = ("holdout-01", "holdout-02", "holdout-03")
NOTE_CITATION = "[note: early-stopping.md > 最佳轮、末轮和早停]"
COMPARISON_QUESTION = "以 run_tiger_20k 为基准，计算 run_tiger_10k 第 9766 步验证 NDCG@20 的倍数和相对增幅。"
COMPARISON_ARGS = {
    "run_id_a": "run_tiger_20k",
    "run_id_b": "run_tiger_10k",
    "metric_name": "NDCG@20",
    "step": 9766,
}


class ScriptedModel:
    """Stub model turns while LangGraph and its ToolNode execute normally."""

    def __init__(self, rounds=(), answer=None, before_first_plan=None):
        self.rounds = iter(rounds)
        self.answer = answer
        self.before_first_plan = before_first_plan
        self.plan_round = 0
        self.response_calls = 0
        self.tool_results = {}
        self.bound_tools = set()
        self.response_messages = []

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = {tool.name for tool in tools}
        return RunnableLambda(self.plan)

    def plan(self, messages):
        if self.plan_round == 0 and self.before_first_plan:
            self.before_first_plan()
        self.plan_round += 1
        for message in messages:
            if isinstance(message, ToolMessage):
                result = json.loads(message.content)
                if "run_id" in result:
                    self.tool_results[result["run_id"]] = result
            elif isinstance(message, AIMessage) and message.tool_calls:
                assert message.additional_kwargs["reasoning_content"] == "offline tool plan"
        calls = next(self.rounds, ())
        return AIMessage(
            content="",
            additional_kwargs={"reasoning_content": "offline tool plan"},
            tool_calls=[
                {
                    "id": f"offline-{self.plan_round}-{position}",
                    "name": name,
                    "args": arguments,
                }
                for position, (name, arguments) in enumerate(calls)
            ],
        )

    def invoke(self, messages, **kwargs):
        self.response_calls += 1
        self.response_messages = messages
        assert self.answer is not None, "unexpected generation"
        return AIMessage(content=self.answer(messages[-1].content, self.tool_results))


@pytest.fixture
def workflow(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    return import_module("tiger_agent_workflow")


def trace(graph, question):
    updates = list(graph.stream({"question": question}, stream_mode="updates"))
    state = {}
    nodes = []
    for update in updates:
        for node, values in update.items():
            nodes.append(node)
            state.update(values)
    return nodes, state


def unexpected_call(*args):
    pytest.fail("unexpected dependency call")


def test_out_of_domain_skips_model_tools_and_retrieval(workflow):
    graph = workflow.build_workflow(model_factory=unexpected_call, retrieve=unexpected_call)
    nodes, state = trace(graph, "请给我一个提高英语词汇量的训练计划。")
    assert nodes == ["router_node", "respond_node"]
    assert state["intent"] == "out_of_domain"
    assert state["rejected"]
    assert state["answer"]


def test_doc_only_uses_rag_and_responds_once(workflow):
    code = "[code: model/main.py:159-181]"
    document = Document(page_content="evaluate 实现", metadata={"source": "main.py", "citation": code})
    model = ScriptedModel(answer=lambda prompt, _: f"这里是评估实现 {code}")
    graph = workflow.build_workflow(
        model_factory=lambda: model,
        retrieve=lambda _: RetrievalResult([document], 0.70, 4.0, False),
    )
    nodes, state = trace(graph, "TIGER 源码里 evaluate 函数如何计算 NDCG@20？")
    assert nodes == ["router_node", "rag_node", "respond_node"]
    assert state["intent"] == "doc_only"
    assert state["citations"] == [code]
    assert code in state["answer"]
    assert model.plan_round == 0
    assert model.response_calls == 1
    system, evidence = (message.content for message in model.response_messages)
    assert "compare_runs" not in system + evidence
    assert "结构化日志" not in system + evidence
    assert code in evidence


def test_rag_gate_rejection_skips_generation(workflow):
    graph = workflow.build_workflow(
        model_factory=unexpected_call,
        retrieve=lambda _: RetrievalResult([], 0.5, 1.0, True),
    )
    nodes, state = trace(graph, "TIGER 论文里的指标怎么算？")
    assert nodes == ["router_node", "rag_node", "respond_node"]
    assert state["intent"] == "doc_only"
    assert state["rejected"] and state["doc_context"] == []
    assert state["answer"] == workflow.REJECTION_ANSWER


def test_log_only_preserves_deterministic_comparison_text(workflow):
    model = ScriptedModel(
        rounds=[(("compare_runs", COMPARISON_ARGS),)],
        answer=lambda prompt, _: "差值为 42，约为 9.99x，增幅 999.99%。两份训练的验证口径需要一致。",
    )
    graph = workflow.build_workflow(model_factory=lambda: model, retrieve=unexpected_call)
    nodes, state = trace(graph, COMPARISON_QUESTION)
    assert nodes == ["router_node", "log_tool_node", "respond_node"]
    assert state["intent"] == "log_only"
    assert state["log_context"][0]["result"]["ratio_text"] == "4.36x"
    assert "4.36x" in state["answer"]
    assert "335.86%" in state["answer"]
    assert "0.028243628135670473" in state["answer"]
    assert "9.99x" not in state["answer"]
    assert "999.99%" not in state["answer"]
    assert "两份训练的验证口径需要一致。" in state["answer"]
    assert {"[run_tiger_20k:9766]", "[run_tiger_10k:9766]"} <= set(state["citations"])
    assert model.bound_tools == {"compare_runs"}
    assert model.plan_round == model.response_calls == 1
    assert len(state["log_context"]) == 1
    system, evidence = (message.content for message in model.response_messages)
    assert "知识库" not in system + evidence
    assert "结构化日志" in evidence
    assert "history" not in evidence


def test_retry_preserves_trace_but_removes_resolved_error_from_evidence_and_answer(workflow):
    failed = {**COMPARISON_ARGS, "metric_name": "validation NDCG@20"}
    model = ScriptedModel(
        rounds=[(("compare_runs", failed),), (("compare_runs", COMPARISON_ARGS),)],
        answer=lambda *_: "比较对象的验证表现更高。",
    )
    graph = workflow.build_workflow(model_factory=lambda: model, retrieve=unexpected_call)
    _, state = trace(graph, COMPARISON_QUESTION)
    first, second = state["log_context"]
    assert "不支持的比较指标" in first["result"]["error"]
    assert second["result"]["ratio_text"] == "4.36x"
    assert model.plan_round == 2
    assert "不支持的比较指标" not in model.response_messages[-1].content
    assert "指标对比未完成" not in state["answer"]
    assert state["answer"].count("335.86%") == 1


@pytest.mark.parametrize("change", [
    {"step": 9767},
    {"metric_name": "test NDCG@20"},
    {"metric_name": "validation Recall@20"},
    {"run_id_a": "run_tiger_10k", "run_id_b": "run_tiger_20k", "metric_name": "validation NDCG@20"},
])
def test_retry_does_not_hide_unrelated_errors(workflow, change):
    model = ScriptedModel(
        rounds=[(("compare_runs", {**COMPARISON_ARGS, **change}),), (("compare_runs", COMPARISON_ARGS),)],
        answer=lambda *_: "按实际记录比较。",
    )
    graph = workflow.build_workflow(model_factory=lambda: model, retrieve=unexpected_call)
    _, state = trace(graph, COMPARISON_QUESTION)
    error = state["log_context"][0]["result"]["error"]
    assert error in model.response_messages[-1].content
    assert error in state["answer"]
    assert "4.36x" in state["answer"]


def test_failure_without_success_is_reported(workflow):
    model = ScriptedModel(rounds=[(("compare_runs", {**COMPARISON_ARGS, "step": 9767}),)])
    graph = workflow.build_workflow(model_factory=lambda: model, retrieve=unexpected_call)
    _, state = trace(graph, COMPARISON_QUESTION.replace("9766", "9767"))
    assert "9767" in state["answer"] and "指标对比未完成" in state["answer"]
    assert "4.36x" not in state["answer"]
    assert model.response_calls == 0


def test_explicit_history_request_keeps_all_tools_and_planning_rounds(workflow):
    model = ScriptedModel(
        rounds=[
            (("compare_runs", COMPARISON_ARGS),),
            (("get_run_metrics", {"run_id": "run_tiger_10k", "include_history": True}),),
        ],
        answer=lambda *_: "训练后段有变化。",
    )
    graph = workflow.build_workflow(model_factory=lambda: model, retrieve=unexpected_call)
    _, state = trace(graph, COMPARISON_QUESTION + "再列出 run_tiger_10k 的逐轮变化。")
    assert state["intent"] == "log_only"
    assert model.bound_tools == {"get_run_metrics", "compare_runs"}
    assert state["log_context"][1]["result"]["history"]
    assert "history" in model.response_messages[-1].content


@pytest.mark.parametrize(("request_text", "second"), [
    ("第 9766 步验证 NDCG@20 和 Recall@20 的倍数", {"metric_name": "Recall@20"}),
    ("第 9766 步和第 514 步验证 NDCG@20 的倍数", {"step": 514}),
    ("第 9766 步验证和测试 NDCG@20 的倍数", {"metric_name": "test.NDCG@20"}),
])
def test_multiple_targets_are_collected_before_responding(workflow, request_text, second):
    model = ScriptedModel(
        rounds=[
            (("compare_runs", COMPARISON_ARGS),),
            (("compare_runs", {**COMPARISON_ARGS, **second}),),
        ],
        answer=lambda *_: "按各自的口径比较。",
    )
    graph = workflow.build_workflow(model_factory=lambda: model, retrieve=unexpected_call)
    _, state = trace(graph, f"以 run_tiger_20k 为基准，计算 run_tiger_10k {request_text}。")
    assert len(state["log_context"]) == 2
    assert state["answer"].count("指标对比**") == 2
    assert model.response_calls == 1


def test_hybrid_branches_run_in_parallel_and_join_once(workflow):
    barrier = Barrier(2)
    note = Document(
        page_content="比较同一评估协议下的验证表现。",
        metadata={"source": "early-stopping.md", "citation": NOTE_CITATION},
    )

    def retrieve(_):
        barrier.wait(timeout=10)
        return RetrievalResult([note], 0.65, 3.0, False)

    def answer(prompt, tool_results):
        assert NOTE_CITATION in prompt
        assert str(tool_results["run_tiger_10k"]["last_observation"]["train_loss"]) in prompt
        return f"训练损失下降，仍需看更长趋势。{NOTE_CITATION}"

    model = ScriptedModel(
        rounds=[(("get_run_metrics", {"run_id": "run_tiger_10k", "include_history": True}),)],
        answer=answer,
        before_first_plan=lambda: barrier.wait(timeout=10),
    )
    graph = workflow.build_workflow(model_factory=lambda: model, retrieve=retrieve)
    nodes, state = trace(graph, "run_tiger_10k 第 19 到 20 轮训练损失怎么变？请结合笔记分析原因。")
    assert len(nodes) == 4
    assert nodes[0] == "router_node"
    assert set(nodes[1:-1]) == {"log_tool_node", "rag_node"}
    assert nodes[-1] == "respond_node"
    assert state["intent"] == "hybrid"
    assert state["log_context"]
    assert state["doc_context"] == [note]
    assert NOTE_CITATION in state["answer"]
    assert model.response_calls == 1
    assert model.bound_tools == {"get_run_metrics", "compare_runs"}
    assert "结构化日志" in model.response_messages[-1].content
    assert "知识库片段" in model.response_messages[-1].content


def holdout_rounds(case_id):
    if case_id == "holdout-03":
        return [(("get_run_metrics", {"run_id": run_id}),) for run_id in (
            "run_tiger_rq_adamw", "run_tiger_codes",
        )]
    history_call = ("get_run_metrics", {"run_id": "run_tiger_10k", "include_history": True})
    if case_id == "holdout-02":
        return [(("get_run_metrics", {"run_id": "run_tiger_10k"}),), (history_call,)]
    return [(history_call,)]


def holdout_answer(case_id, note_citation, prompt, logs):
    assert note_citation in prompt
    if case_id == "holdout-03":
        rq = logs["run_tiger_rq_adamw"]["last_collision_evaluation"]
        export = logs["run_tiger_codes"]
        assert str(rq["collision_rate"]) in prompt and str(export["initial_collision_rate"]["value"]) in prompt
        return (
            f"RQ-VAE 训练结束时记录的碰撞率为 {rq['collision_rate']} [run_tiger_rq_adamw:epoch{rq['epoch']}]。"
            f"语义 ID 导出阶段记录的初始碰撞率为 {export['initial_collision_rate']['value']} [run_tiger_codes:line79]，"
            f"最终有 {export['final_unique_codes']['value']} 个唯一编码 [run_tiger_codes:line80]，"
            f"输出形状为 {export['output']['shape']} [run_tiger_codes:line81]。"
            f"两条碰撞率记录属于不同阶段，需先核对统计口径。{note_citation}"
        )
    log = logs["run_tiger_10k"]
    before, after = log["history"][-2:]
    a_step, b_step = before["optimizer_steps"], after["optimizer_steps"]
    assert str(a_step) in prompt and str(b_step) in prompt
    recorded_steps = f"[run_tiger_10k:{a_step}] [run_tiger_10k:{b_step}]"
    if case_id == "holdout-02":
        config = log["config"]
        count = log["last_logged_early_stop_counter"]["value"]
        stopping_code = "[code: model/main.py:339-355]"
        assert stopping_code in prompt
        return (
            f"第 {after['epoch']} 轮增加 {b_step - a_step} 步（{a_step} 至 {b_step}）。"
            f"累计步数达到 max_steps={config['max_steps']}，同时达到 num_epochs={config['num_epochs']}。"
            f"早停计数 {count} 低于阈值 {config['early_stop']}，此时代码的步数上限分支也满足退出条件。"
            f"{recorded_steps} {note_citation} {stopping_code}"
        )
    return (
        f"第 {before['epoch']} 到 {after['epoch']} 轮，"
        f"训练损失从 {before['train_loss']:.6f} 降到 {after['train_loss']:.6f}，"
        f"验证 NDCG@20 从 {before['validation']['NDCG@20']:.6f} 降到 {after['validation']['NDCG@20']:.6f}，"
        f"验证 Recall@20 从 {before['validation']['Recall@20']:.6f} 降到 {after['validation']['Recall@20']:.6f}。"
        f"{recorded_steps} 这个末轮变化需要结合更长趋势、多次复现和测试集证据判断。{note_citation}"
    )


def run_holdout_trace():
    """Write actual node and tool traces while simulating the model offline."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, str(EXAMPLES))
    workflow = import_module("tiger_agent_workflow")
    index = HybridKnowledgeStore(ROOT / ".rag_store", FastEmbedEncoder(EMBEDDING_MODEL))
    fixture = json.loads((EXAMPLES / "knowledge_retrieval_eval.json").read_text(encoding="utf-8"))
    cases = []
    for item in fixture:
        case_id = item["id"]
        if case_id not in TRACE_QUESTIONS:
            continue
        question = item["question"]

        def answer(prompt, tool_results):
            note = re.search(r"\[note: " + re.escape(item["expected_note"]) + r"[^\]\n]*\]", prompt)
            assert note
            return holdout_answer(case_id, note[0], prompt, tool_results)

        model = ScriptedModel(rounds=holdout_rounds(case_id), answer=answer)
        graph = workflow.build_workflow(model_factory=lambda: model, retrieve=index.retrieve)
        nodes, state = trace(graph, question)
        assert len(nodes) == 4 and nodes[0] == "router_node" and nodes[-1] == "respond_node"
        assert set(nodes[1:-1]) == {"log_tool_node", "rag_node"}
        assert nodes.count("respond_node") == 1 == model.response_calls
        assert state["intent"] == "hybrid" and not state["rejected"]
        assert any(source.startswith(f"[note: {item['expected_note']} ") for source in state["citations"])
        cases.append({
            "id": case_id,
            "question": question,
            "nodes": nodes,
            "state": {
                **state,
                "doc_context": [doc.metadata for doc in state["doc_context"]],
            },
        })
    assert len(cases) == len(TRACE_QUESTIONS)
    path = ROOT / ".rag_store" / "stategraph_holdout_trace.json"
    path.write_text(
        json.dumps({"model_mode": "offline scripted model", "cases": cases}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(path)  # noqa: T201


if __name__ == "__main__":
    run_holdout_trace()
