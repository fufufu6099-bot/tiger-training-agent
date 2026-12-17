"""Run the TIGER log and knowledge tools in a native LangGraph workflow."""

import re
from collections.abc import Callable
from typing import Literal, Required, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from metrics_tool import RUN_FILES
from tiger_agent_logs import LogToolResult, collect_log_context
from tiger_agent_response import respond_with_evidence

from retrieval_graph.hybrid_retrieval import RetrievalResult

Intent = Literal["log_only", "doc_only", "hybrid", "out_of_domain"]
RUN_ID_PATTERN = re.compile(r"(?<![a-z0-9_])run_[a-z0-9_]+", re.IGNORECASE)
INTERPRETATION = re.compile(
    r"为什么|原因|解释|分析|排查|诊断|结合|参考|引用|依据|证据|哪个阶段|能否直接比较|"
    r"是否能直接比较|比较的局限|源码|论文|笔记|文档|\b(?:why|explain|diagnose|interpret)\b",
    re.IGNORECASE,
)
DOMAIN_TERMS = re.compile(
    r"tiger|recbole|rq[-_ ]?vae|sinkhorn|ndcg|recall@|早停|验证集|推荐系统|"
    r"训练(?:日志|指标|损失|预算|轮次)|语义\s*id|数据泄漏|optimizer\s+step",
    re.IGNORECASE,
)
OUTSIDE_TOPICS = re.compile(
    r"\b(?:excel|powerpoint|javascript)\b|猫咪|猫的指甲|餐厅|手机相机|考勤表|会议纪要|"
    r"健身|英语词汇|天气预报|旅游攻略",
    re.IGNORECASE,
)
REJECTION_ANSWER = "没找到相关资料"


class AgentState(TypedDict, total=False):
    """Hold the question, evidence from both branches, and the final answer."""

    question: Required[str]
    intent: Intent
    log_context: list[LogToolResult]
    doc_context: list[Document]
    citations: list[str]
    rejected: bool
    answer: str
    run_ids: tuple[str, ...]
    unknown_run_ids: tuple[str, ...]
    max_dense_cosine: float | None
    max_bm25_score: float | None


def router_node(state: AgentState) -> AgentState:
    """Classify known log requests and explicit domain or off-topic signals."""
    question = state["question"]
    run_ids = tuple(dict.fromkeys(match.lower() for match in RUN_ID_PATTERN.findall(question)))
    unknown = tuple(run_id for run_id in run_ids if run_id not in RUN_FILES)
    intent: Intent
    if run_ids:
        intent = "hybrid" if INTERPRETATION.search(question) else "log_only"
    elif not question.strip() or (OUTSIDE_TOPICS.search(question) and not DOMAIN_TERMS.search(question)):
        intent = "out_of_domain"
    else:
        # Ambiguous questions let the existing retrieval gate assess the corpus evidence.
        intent = "doc_only"
    return {
        "intent": intent, "run_ids": run_ids, "unknown_run_ids": unknown,
        "log_context": [], "doc_context": [], "citations": [], "answer": "",
        "rejected": intent == "out_of_domain", "max_dense_cosine": None, "max_bm25_score": None,
    }


def route_from_intent(state: AgentState) -> list[str]:
    """Dispatch one or both evidence branches using the router's state."""
    if state["unknown_run_ids"]:
        return ["respond_node"]
    return {
        "out_of_domain": ["respond_node"],
        "log_only": ["log_tool_node"],
        "doc_only": ["rag_node"],
        "hybrid": ["log_tool_node", "rag_node"],
    }[state["intent"]]


def respond_after_single_branch(state: AgentState) -> list[str]:
    """Schedule the response for a single branch and let the hybrid join wait."""
    return [] if state["intent"] == "hybrid" else ["respond_node"]


def build_workflow(
    *, model_factory: Callable[[], BaseChatModel], retrieve: Callable[[str], RetrievalResult]
):
    """Compile the workflow with lazy model and knowledge-base dependencies."""

    def log_tool_node(state: AgentState) -> AgentState:
        logs = collect_log_context(
            model_factory(), state["question"], state["run_ids"], log_only=state["intent"] == "log_only",
        )
        return {"log_context": logs}

    def rag_node(state: AgentState) -> AgentState:
        result = retrieve(state["question"])
        return {
            "doc_context": result.hits, "rejected": result.rejected,
            "max_dense_cosine": result.max_dense_cosine, "max_bm25_score": result.max_bm25_score,
        }

    def respond_node(state: AgentState) -> AgentState:
        if state["unknown_run_ids"]:
            names = ", ".join(sorted(state["unknown_run_ids"]))
            available = ", ".join(sorted(RUN_FILES))
            return {"answer": f"找不到训练记录：{names}。\n可用记录：{available}。"}
        if state["rejected"] and not state["run_ids"]:
            return {"answer": REJECTION_ANSWER}
        answer, citations = respond_with_evidence(
            model_factory, state["question"], state["log_context"], state["doc_context"], state["run_ids"],
            intent=state["intent"],
        )
        return {"answer": answer, "citations": citations}

    graph = StateGraph(AgentState)
    graph.add_node("router_node", router_node)
    graph.add_node("log_tool_node", log_tool_node)
    graph.add_node("rag_node", rag_node)
    graph.add_node("respond_node", respond_node)
    graph.add_edge(START, "router_node")
    graph.add_conditional_edges("router_node", route_from_intent, ["log_tool_node", "rag_node", "respond_node"])
    graph.add_conditional_edges("log_tool_node", respond_after_single_branch, ["respond_node"])
    graph.add_conditional_edges("rag_node", respond_after_single_branch, ["respond_node"])
    graph.add_edge(["log_tool_node", "rag_node"], "respond_node")
    graph.add_edge("respond_node", END)
    return graph.compile()
