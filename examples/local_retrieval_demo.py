"""Answer training questions with a local knowledge base and log analysis tools."""

import argparse
import json
from dataclasses import asdict
from getpass import getpass
from pathlib import Path
from subprocess import SubprocessError
from sys import stderr

from deepseek_credentials import load_deepseek_api_key, save_deepseek_api_key
from deepseek_model import DeepSeekChatModel
from tiger_agent_workflow import build_workflow

from retrieval_graph.hybrid_retrieval import (
    EMBEDDING_MODEL,
    HybridKnowledgeStore,
    RetrievalResult,
    SyncReport,
)
from retrieval_graph.knowledge_sources import iter_sources
from retrieval_graph.local_retrieval import FastEmbedEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_deepseek_model(key: str) -> DeepSeekChatModel:
    """Create the chat model used when the workflow requires generation."""
    return DeepSeekChatModel(
        model="deepseek-flash",
        base_url="https://api.deepseek.com",
        api_key=key,
        use_responses_api=False,
        disable_streaming=True,
        timeout=60,
        extra_body={"thinking": {"type": "enabled"}},
    )


def main() -> None:
    """Run the compiled workflow and display the resulting evidence."""
    parser = argparse.ArgumentParser(description="从训练日志和本地知识库获取证据")
    parser.add_argument("question", nargs="?", help="要问的训练问题，例如比较 run_a 和 run_b")
    parser.add_argument("--knowledge-base", type=Path, default=PROJECT_ROOT / "knowledge_base")
    parser.add_argument("--tiger-repo", type=Path, help="TIGER 仓库在本机的目录")
    parser.add_argument("--rag-store", type=Path, default=PROJECT_ROOT / ".rag_store")
    parser.add_argument("--index-only", action="store_true", help="仅更新索引并输出切片统计")
    parser.add_argument("--trace", action="store_true", help="显示 LangGraph 节点和路由")
    args = parser.parse_args()
    if not args.question and not args.index_only:
        parser.error("请提供一个问题，或使用 --index-only。")

    def open_store() -> tuple[HybridKnowledgeStore, SyncReport]:
        if not args.knowledge_base.is_dir():
            parser.error(f"知识库目录不存在：{args.knowledge_base}")
        tiger_repo = args.tiger_repo or args.knowledge_base / "tiger_repo"
        if args.tiger_repo is not None and not tiger_repo.is_dir():
            parser.error(f"TIGER 仓库目录不存在：{tiger_repo}")
        store = HybridKnowledgeStore(args.rag_store, FastEmbedEncoder(EMBEDDING_MODEL))
        stats = store.sync(iter_sources(args.knowledge_base, tiger_repo if tiger_repo.is_dir() else None))
        return store, stats

    if args.index_only:
        _, stats = open_store()
        print(json.dumps(asdict(stats), ensure_ascii=False, indent=2))
        return

    model = None
    new_key = ""

    def model_factory() -> DeepSeekChatModel:
        nonlocal model, new_key
        if model is None:
            try:
                key = load_deepseek_api_key()
            except (OSError, SubprocessError):
                parser.exit(1, "无法读取本机的 DeepSeek 凭据。请检查凭据文件或设置 ML_LOG_AGENT_API_KEY。\n")
            if not key:
                new_key = key = getpass("DeepSeek API Key：").strip()
            if not key:
                parser.exit(1, "DeepSeek API Key 不能为空。\n")
            model = make_deepseek_model(key)
        return model

    def retrieve(question: str) -> RetrievalResult:
        store, _ = open_store()
        return store.retrieve(question)

    question = args.question or ""
    print(f"问题：{question}")
    workflow = build_workflow(model_factory=model_factory, retrieve=retrieve)
    answer = ""
    for event in workflow.stream({"question": question}, stream_mode="updates"):
        for node, update in event.items():
            if args.trace:
                intent = f"（{update['intent']}）" if "intent" in update else ""
                print(f"[工作流] {node}{intent}")
            if node == "rag_node":
                score = update["max_dense_cosine"]
                if score is not None:
                    print(f"最高相似度：{score:.3f}，最高归一化 BM25：{update['max_bm25_score']:.3f}")
                for doc in update["doc_context"]:
                    print(f"命中片段：{doc.metadata['citation']}\n{doc.page_content.strip()}")
            elif node == "log_tool_node":
                for call in update["log_context"]:
                    arguments = json.dumps(call["args"], ensure_ascii=False)
                    print(f"[指标工具请求] {call['tool']}({arguments})")
                    payload = {key: value for key, value in call["result"].items() if key != "history"}
                    label = "指标工具错误" if "error" in payload else "指标工具结果"
                    print(f"[{label}] {json.dumps(payload, ensure_ascii=False)}")
            elif node == "respond_node":
                answer = update["answer"]

    if new_key:
        try:
            save_deepseek_api_key(new_key)
        except (OSError, SubprocessError):
            print("本次回答成功，但无法保存 DeepSeek 凭据。下次运行可能需要重新输入。", file=stderr)
    print(f"\nDeepSeek 回答：{answer}" if model is not None else answer)


if __name__ == "__main__":
    main()