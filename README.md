# TIGER-Agent · 推荐模型训练排障助手

用自然语言对比 TIGER 训练记录、核对评估指标，结合实验笔记解释可能的原因。LangGraph 负责分配任务，Python 工具从日志快照取数并计算差值，检索模块提供带出处的参考资料。

> **在同样的第 9,766 个 optimizer step，两次训练的验证 NDCG@20 相差多少？能归因于学习率吗？**

| 实验 | 轮次 | 验证 NDCG@20 | 原日志行号 |
| --- | ---: | ---: | ---: |
| [run_tiger_20k](examples/runs/tiger/run_tiger_20k.json)（基准 A） | 19 | 0.00840937 | 154–155 |
| [run_tiger_10k](examples/runs/tiger/run_tiger_10k.json)（对比 B） | 19 | 0.03665299 | 169–170 |

B 约为 A 的 **4.36 倍**，相对增幅 **335.86%**。计算使用快照中的完整精度，表格保留八位小数。两次实验同时改变了学习率、调度和训练预算，单凭这组结果无法判断哪项改动带来了提升。下一次对照可以先固定调度和预算，只调整学习率。[实验对照笔记](knowledge_base/notes/experiment-comparison.md)

### 实际问答示例

![Agent 实际问答](static/answer.png)

用户要求对比两次 TIGER 训练实验在相同 optimizer step 下的验证指标。
Agent 调用指标工具完成数值计算，并结合实验对照笔记分析学习率、
调度策略和训练预算同时变化带来的归因限制，给出下一步单变量对照实验建议。

## 快速开始

在克隆后的项目根目录运行以下命令。需要 [uv](https://docs.astral.sh/uv/) 和 Python 3.11 或 3.12，以下示例使用 3.11。建议在新环境安装，`uv sync` 会同步项目的 `.venv`。

### 1. 复现上面的数值

```sh
uv sync --locked --python 3.11 --no-default-groups --extra local --group test
uv run --no-sync python -X utf8 examples/metrics_tool.py run_tiger_20k run_tiger_10k --step 9766
```

这一步直接调用本地指标工具，无需 API Key 或向量模型。输出 JSON 包含两个取值、步数、行号、`ratio_text` 和 `rel_increase_pct_text`。去掉 `--step 9766` 可改为比较各自的最佳验证值。指定不存在的步数会报错，程序不会代用相邻记录。

### 2. 试用自然语言问答

```sh
uv run --no-sync python -X utf8 examples/local_retrieval_demo.py --trace "以 run_tiger_20k 为基准，计算 run_tiger_10k 第 9766 步验证 NDCG@20 的倍数和相对增幅。结合实验对照笔记解释能否归因于学习率。"
```

首次检索会下载 `BAAI/bge-small-zh-v1.5`。可提前运行 `uv run --no-sync python -X utf8 examples/local_retrieval_demo.py --index-only` 建索引，无需 DeepSeek 凭据。

**数据与费用**　问答使用 DeepSeek API，可能产生费用。问题、相关结构化日志和检索片段会随请求发给模型。请先确认资料可以外发。脚本读取环境变量 `ML_LOG_AGENT_API_KEY` 或 `DEEPSEEK_API_KEY`，也可以按提示输入。Windows 上交互输入的密钥在回答成功后会加密保存在当前用户目录。[凭据和自定义数据说明](examples/README.md)

## 工作流

```mermaid
flowchart TD
    Q[训练问题] --> R{规则路由}
    R -->|日志或指标| L[日志工具]
    R -->|文档问题| D[混合检索]
    R -->|复合问题| P[并行执行]
    P --> L
    P --> D
    L --> A[汇合本次请求的证据]
    D --> A
    A --> F[生成解释并附加计算结果和引用]
    R -->|明确域外或未知运行| X[拒答或提示可用运行]
    A -->|纯文档检索未通过阈值| X
```

- **日志工具**　读取 CSV 和 TIGER 的 T5、RQ-VAE、语义码导出快照。对比时区分验证与测试、指标名和步数。基准为零时保留绝对差，明确说明倍数不可计算。
- **检索**　SQLite 记录文件摘要、向量和词项。向量与 BM25 各取前 15 条，按 RRF 融合后返回前 5 条。最高余弦分低于 0.60 且最高归一化 BM25 分低于 2.0 时，返回空证据。
- **回答**　复合问题并行查询两路证据。比较数值和对应的日志位置由程序拼入回答。模型生成的解释仍需核对原始资料。

### 工作流执行记录

![LangGraph 工作流执行记录](static/trace.png)

对于同时包含指标计算和原因分析的问题，LangGraph 将任务分配给
日志工具和知识库检索两个并行分支。

本次检索的最高余弦相似度为 0.621，最高归一化 BM25 分数为 1.258。
向量检索达到阈值，两路候选经过 RRF 排名融合后返回 5 个知识片段。
回答节点汇合日志指标与检索证据，生成带有来源引用的回答。

## 测试与评测

```sh
uv run --no-sync python -m pytest -q tests --ignore=tests/integration_tests
uv run --no-sync python -X utf8 examples/eval_45.py --bundled
```

第一条命令运行本地测试，不需要下载模型。第二条命令读取[评测题](examples/knowledge_retrieval_eval_45.json)，只为随仓库提供的笔记和 RecBole 文档建立独立索引，生成 `.rag_store/bundled/report.json`。首次运行需要模型下载或已有缓存，无需 DeepSeek API。

| 本地回放指标 | 结果 | 统计口径 |
| --- | ---: | --- |
| 首轮路由正确 | 34 / 37 | 四类意图，按检索前的路由计分 |
| Hit@3 | 18 / 18 | 带标注检索目标的问题，前三条至少一条命中 |
| 指标对比正确 | 8 / 8 | 5 道题中的 8 组数值和来源核对 |
| 域外拒答 | 15 / 15 | 路由直接拒答 12 题，检索阈值拦下其余 3 题 |

这组小样本包含校准题。回放使用实际工作流、检索和日志工具，固定工具请求并跳过自由文本生成，未衡量在线模型的选工具能力或回答质量。完整 45 题另有 8 题依赖特定论文或第三方源码，仓库未附带这些材料。

### 域外问题与误判分析

![域外问题拒答案例](static/rejection.png)

当用户使用 TIGER 表示宠物名字时，规则路由仍将问题分配给文档检索。

本次检索的最高余弦相似度为 0.438，最高归一化 BM25 分数为 0.442，
均低于对应阈值，系统最终返回“没找到相关资料”。

该案例在评测中计为首轮路由错误、最终拒答正确。

## 代码与资料

| 入口 | 用途 |
| --- | --- |
| [工作流](examples/tiger_agent_workflow.py) · [工具调用](examples/tiger_agent_logs.py) · [回答](examples/tiger_agent_response.py) | 路由、并行分支、证据汇合与引用 |
| [语料切分](src/retrieval_graph/knowledge_sources.py) · [混合检索](src/retrieval_graph/hybrid_retrieval.py) | 文档、源码和 PDF 的切分、索引与检索 |
| [实验指南](examples/TIGER_GUIDE.md) · [运行指南](examples/README.md) | 实验覆盖、问题示例、导入日志与评测 |
| [实验快照](examples/runs/) · [知识库](knowledge_base/) | 2 份 CSV、9 份结构化快照、8 篇笔记和 RecBole 评估文档 |

## 来源与许可

基于 LangChain 的 [retrieval-agent-template](https://github.com/langchain-ai/retrieval-agent-template) 开发，保留原始 [MIT 许可证](LICENSE)。仓库中的 `langgraph.json` 和 `tests/integration_tests` 对应上游通用检索图。TIGER 工作流的入口是 [local_retrieval_demo.py](examples/local_retrieval_demo.py)。RecBole 评估资料保留 [RUCAIBox 的许可声明](knowledge_base/recbole_eval/LICENSE)。
