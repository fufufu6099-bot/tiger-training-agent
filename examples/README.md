# 训练实验排障 Agent

使用一个 LangGraph `StateGraph` 路由训练排障问题。纯指标题查询 CSV 或 TIGER 日志，纯文档题查询本地知识库，复合题并行执行两路并汇合证据。明确的域外问题直接拒答。

`knowledge_base/notes/` 下有 8 篇排障笔记，覆盖泛化与早停、学习率、复现、排名指标、实验对照、TIGER 语义码、步数与耗时、数据划分。知识库提供方法，实验指标来自本机工具读取的证据。

## 从项目根目录运行

先按[项目首页](../README.md)安装依赖。以下示例使用 Windows PowerShell。其他平台可将 `.\.venv\Scripts\python.exe` 换成 `uv run --no-sync python`，并将路径分隔符改为 `/`。

无需访问模型的指标对比可直接运行：

```powershell
uv run --no-sync python -X utf8 examples/metrics_tool.py run_tiger_20k run_tiger_10k --step 9766
uv run --no-sync python -X utf8 examples/metrics_tool.py run_a run_b --metric val_loss
```

下面的自然语言问答会调用 DeepSeek。只使用允许外发的日志和文档。

```powershell
.\.venv\Scripts\python.exe -X utf8 .\examples\local_retrieval_demo.py "请查 run_tiger_10k 和 run_tiger_20k，各自的最佳验证 NDCG@20 和最佳轮是哪一轮？"
```

添加 `--trace` 可以显示实际执行的节点和路由。`compare_runs` 给出的差值、倍数、百分比和引用由程序写入最终回答。

两份运行只比较一项明确的指标时，工作流可只绑定 `compare_runs`，取得目标结果后直接生成回答。逐轮变化、多项指标或复合分析仍可按需读取历史日志。执行轨迹保留失败的工具请求，若同一请求随后成功，回答会忽略已解决的错误。纯文档题只向回答模型提供检索片段，纯日志题只提供日志证据。

FastEmbed 和 BM25 各自召回至多 15 个片段，再按 RRF 融合排名，返回前 5 个。BM25 保留完整术语，同时索引代码标识符的子词，匹配代码声明时提高该片段的词法分。只有最高余弦分低于 `0.60`、最高归一化 BM25 分也低于 `2.0` 时，知识库才拒答。归一化 BM25 将词法总分除以查询去重词项数的平方根。带运行编号的问题仍可查对应日志。模型用 `deepseek-flash`，开启思考模式，并为工具回合回传前次响应的上下文字段。

脚本优先读取 `ML_LOG_AGENT_API_KEY` 或 `DEEPSEEK_API_KEY`。在 Windows 上，首次按终端提示输入的 Key 会在回答成功后加密保存到 `%LOCALAPPDATA%\ml-log-agent-deepseek.credential`。同一 Windows 账户在新的 PowerShell 窗口运行上面的命令时会自动复用，之前通过 PowerShell 启动器保存的凭据也可直接复用。

[TIGER 实验指南](TIGER_GUIDE.md) 包含日志覆盖、验证题、另外三道实操题、模板参数及八项定制。

## 导入和评测知识库

默认扫描 `knowledge_base/notes/`、`knowledge_base/recbole_eval/`、`knowledge_base/paper/` 和 `knowledge_base/tiger_repo/`。笔记和 RecBole 文档按 Markdown 或 RST 标题切分。Python 源码按符号边界切分，仓库收录 `.py`、`.yaml` 和 `.sh`。论文引用附 PDF 页码，代码引用附原文件的行号。通过 `--tiger-repo '本机仓库路径'` 可以改用另一个本机 TIGER 仓库。不同语料可以用 `--rag-store` 指定独立的索引目录。

仅更新索引并查看各类型切片数，或复跑原有 25 条离线检索题。

```powershell
.\.venv\Scripts\python.exe -X utf8 .\examples\local_retrieval_demo.py --index-only
.\.venv\Scripts\python.exe -X utf8 .\examples\eval_knowledge_retrieval.py --details
```

本地 `.rag_store/index.sqlite3` 保存向量、BM25 词项和切片元数据。每次刷新按文件内容的 MD5 跳过未变动文件，只重建有变化的文件并移除已删除的来源。首次入库后，两条命令都可以使用已有的 FastEmbed 缓存离线运行。

论文、OCR 文本和第三方 TIGER 源码仅供本地导入，默认不随仓库分发。PDF 优先提取文本层。给没有文本层的新论文生成 OCR 文本时，请在 Python 3.11 或 3.12 环境安装 `.[local,ocr]`，运行 `uv run --no-sync python -m retrieval_graph.knowledge_sources --ocr-paper '论文路径.pdf'`。

### 选择评测范围

- `uv run --no-sync python -X utf8 examples/eval_45.py --bundled` 使用笔记、RecBole 文档和样例快照回放 37 题，单独写入 `.rag_store/bundled/`，不会替换完整索引。
- 完整 45 题需要先导入与[题集](knowledge_retrieval_eval_45.json)中路径、页码和符号匹配的论文与源码。用 `--index-only` 建好默认索引后，运行 `uv run --no-sync python -X utf8 examples/eval_45.py`。缺少这些材料会影响 8 道题的结果。
- 完整评测可选的 `--live-six` 会向 DeepSeek 发送最多 6 道题及相关证据，可能产生费用。默认不发起生成请求。
- `examples/notes/` 保留原 25 题向量基线的笔记副本。维护当前知识库时请编辑 `knowledge_base/notes/`。

## 添加一份 TIGER 日志

从项目服务器导出原始日志后，在项目根目录选择 `t5`、`rqvae` 或 `codes` 作为读取格式。例如：

```powershell
.\.venv\Scripts\python.exe -X utf8 .\examples\tiger_log.py t5 'D:\导出的日志\train.log' .\examples\runs\tiger\run_tiger_next.json --source '新实验/train.log'
.\.venv\Scripts\python.exe -X utf8 .\examples\local_retrieval_demo.py "run_tiger_next 的最高验证 NDCG@20 出现在哪一轮？"
```

工具会加载 `examples/runs/tiger/run_tiger_*.json`。导入器保留关键日志行号，可以对照原文。请给新实验选择新的文件名，避免覆盖已纳入版本管理的样例。新快照默认由 Git 忽略。普通 CSV 样例仍可用 `run_a` 和 `run_b` 查询最佳验证损失。

## 在另一台电脑准备环境

推荐使用 Python 3.11 或 3.12。在项目根目录按锁文件安装本地检索和测试依赖。

```powershell
uv sync --locked --python 3.11 --no-default-groups --extra local --group test
```

向量模型缓存位于项目的 `.cache/fastembed`，首次运行可能下载模型。
