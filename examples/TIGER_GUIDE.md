# TIGER 科研 Agent 复盘与定制指南

## 实验快照与证据范围

[runs/tiger](runs/tiger/) 包含 4 份 T5 训练快照、3 份 RQ-VAE 训练快照和 2 份语义码导出快照。快照保留运行标识、原日志相对名称、行号、指标、训练配置和必要的时间点。表中路径用于标识来源，原始日志不随仓库分发。工具按问题提供摘要，或在 `include_history=true` 时附上最多 60 条记录及总数。

| 运行编号 | 日志位置 | 覆盖范围 |
| --- | --- | --- |
| `run_tiger_10k` | `beauty-experiment2-t5-10000steps-ypYsQl/train.log` | 20 轮观察，20 次验证 |
| `run_tiger_20k` | `beauty-adamw-NvDKdu/t5-paper-20000steps.log` | 39 轮观察，39 次验证 |
| `run_tiger_10ep` | `beauty-adamw-NvDKdu/t5-new-codes-10ep.log` | 记录到第 4 轮训练，只有前 3 轮有验证 |
| `run_tiger_formal` | `logs/tiger-formal.log` | 10 轮观察，10 次验证 |
| `run_tiger_rq_paper` | `beauty-paper-8ZwDSI/rqvae.log` | 记录到零起始编号的第 1337 轮 |
| `run_tiger_rq_adamw` | `beauty-adamw-NvDKdu/rqvae.log` | 20,000 轮训练记录，带末尾最佳碰撞率 |
| `run_tiger_rq_formal` | `logs/rqvae-formal.log` | 1,900 轮训练记录，日志明确记录早停 |
| `run_tiger_codes` | `beauty-adamw-NvDKdu/generate-code.log` | 导出 12,101 行、4 列，记录 12,101 个唯一编码 |
| `run_tiger_codes_formal` | `logs/generate_code-formal.log` | 另一份导码产物，导出规模相同 |

CSV 示例用验证损失最小值选最佳轮。TIGER T5 用验证 `NDCG@20` 最大值。RQ-VAE 日志提供重建损失和碰撞率。导码输出给出另一处理阶段的碰撞率、唯一代码数及形状。

## 对照实验示例

> 请比较 run_tiger_10k 和 run_tiger_20k 的验证 NDCG@20。在相同的第 9766 个 optimizer step 各是多少，各自全程最高验证值和最佳轮是多少？请引用实验对照或推荐评估笔记，说明学习率调度和训练预算同时变化时能得出什么结论。

| 运行 | 第 9,766 步验证 NDCG@20 | 全程最高验证 NDCG@20 | 对应最佳轮的测试 NDCG@20 |
| --- | ---: | ---: | ---: |
| `run_tiger_10k` | 0.03665299 | 0.03665299，第 19 轮 | 0.02508677，第 19 轮 |
| `run_tiger_20k` | 0.00840937 | 0.01028837，第 35 轮 | 0.00724346，第 35 轮 |

10k 日志的对齐值见原日志第 169–170 行，20k 见第 154–155 行。两份日志记录的数据集、语义码文件、种子、模型规模、beam 和 K 对得上。学习率、调度名和预算同时变化，比较结果应表述为观察差异。若要归因，固定其余条件，再单独比较学习率或调度器。

使用以下命令进行联机问答，需要 DeepSeek API Key。只核对指标时，可使用[离线对比命令](README.md)。

```powershell
.\.venv\Scripts\python.exe -X utf8 .\examples\local_retrieval_demo.py "请比较 run_tiger_10k 和 run_tiger_20k 的验证 NDCG@20。在相同的第 9766 个 optimizer step 各是多少，各自全程最高验证值和最佳轮是多少？请引用实验对照或推荐评估笔记，说明学习率调度和训练预算同时变化时能得出什么结论。"
```

## 下一组三道实操题

1. `run_tiger_10k` 第 19 到 20 轮的训练损失、验证 NDCG@20 和 Recall@20 各怎么变？请标出看得出什么、证据还缺什么。
2. `run_tiger_10k` 第 20 轮只增加了多少 optimizer step？结合 `max_steps`、`num_epochs` 和日志中的早停计数分析这次停止。
3. 对照 `run_tiger_rq_adamw` 和 `run_tiger_codes` 的碰撞率、唯一编码数及输出形状。分别来自哪个阶段，是否能直接比较？

## 其余六个调查方向

1. 比较 `run_tiger_10k` 的 Recall@5、NDCG@5 和 NDCG@20，各自的最佳轮是否一致。
2. 哪些轮次记录了测试集结果？在 `run_tiger_10k` 中应引用哪个 checkpoint 的测试 NDCG@20，末轮测试值是否存在。
3. `run_tiger_10ep` 配额为 10 轮，当前日志是否覆盖全部 10 轮？最后观察点和最后验证点分别是什么。
4. `run_tiger_formal` 与 `run_tiger_10k` 使用的语义码产物有什么区别，还需要哪些信息才能解释分数差异。
5. 按日志时间戳，训练、验证与测试的中位耗时分别多少，优先在哪个阶段测性能。
6. `run_tiger_rq_paper` 与 `run_tiger_rq_adamw` 的优化器、学习率、调度和碰撞率有哪些变化，下一次如何做单变量对照。

旧版只索引 8 篇笔记，离线评测按 `0.565` 余弦阈值复现该基线。当前检索只在最高余弦分低于 `0.60`、最高归一化 BM25 分也低于 `2.0` 时拒答。在项目根目录运行 `python examples/eval_knowledge_retrieval.py --details`，可以看到每题的两项门控分数和召回结果。

## 上游 Setup 与本地设置

| README 项目 | 作用与配置 | 你的本地示例 |
| --- | --- | --- |
| Elasticsearch Serverless | 托管搜索和向量索引。服务管理底层资源，模板用 `retriever_provider=elastic`、`ELASTICSEARCH_URL` 和 `ELASTICSEARCH_API_KEY`。 | 本地示例将向量、BM25 词项和元数据存入 `.rag_store/index.sqlite3`。 |
| Elastic Cloud Hosted | 托管 Elasticsearch 集群，可以配置集群容量等。模板同样使用 `elastic`、URL 和 API Key。 | 需要持久化、大语料或服务端检索时可评估。 |
| Local Elasticsearch (Docker) | 自己运行 Elastic 容器。模板用 `elastic-local`，配置 URL、`ELASTICSEARCH_USER`、`ELASTICSEARCH_PASSWORD`。宿主机访问示例通常使用 `localhost:9200`，容器访问宿主服务时可用 `host.docker.internal`。 | 重启后复用 SQLite 索引，文件内容变动时增量更新。 |
| MongoDB Atlas | 文档数据库加向量检索。配置 `mongodb`、`MONGODB_URI`，模板默认集合为 `langgraph_retrieval_agent.default`，向量字段为 `embedding`。索引维度跟 embedding 输出一致，配置 `user_id` 过滤。 | 本地示例通过 `--rag-store` 为不同语料选择索引目录。 |
| Pinecone Serverless | 托管专用向量索引。配置 `pinecone`、`PINECONE_API_KEY`、`PINECONE_INDEX_NAME`，创建索引时选云、区域、维度与距离。 | BGE 模型的输出为 512 维。 |
| Setup Model / Anthropic | `query_model` 负责查询改写，`response_model` 负责生成回答。模板默认写的是 Claude 3 Haiku 与 Claude 3.5 Sonnet，`ANTHROPIC_API_KEY` 是对应服务的凭据。 | 单轮检索用原问题。回答与工具选择用 `deepseek-flash` Chat Completions，已开启思考模式。 |
| Setup Embedding Model | 索引时把文本、检索时把问题编码成同一向量空间。README 示例默认 `openai/text-embedding-3-small`，也介绍 Cohere。 | FastEmbed 在 CPU 运行 `BAAI/bge-small-zh-v1.5`，与 BM25 各召回前 15 个片段，RRF 融合后取前 5 个。 |

参考：[上游 README](https://github.com/langchain-ai/retrieval-agent-template/blob/main/README.md) · [Elastic Hosted 与 Serverless](https://www.elastic.co/docs/deploy-manage/deploy/elastic-cloud/differences-from-other-elasticsearch-offerings) · [MongoDB Vector Search](https://www.mongodb.com/docs/vector-search/indexes/vector-search-type/) · [Pinecone 索引](https://docs.pinecone.io/guides/indexes/create-an-index) · [BGE 模型卡](https://huggingface.co/BAAI/bge-small-zh-v1.5)

这张表里的模型是 Agent 使用的生成模型和 embedding。TIGER 训练本身是另一套配置。10k 的运行日志第 1 行记录 `max_steps=10000`、`num_epochs=20`、`batch_size=256`、`infer_size=96`、`lr=1e-4`、`lr_schedule=constant`、`seed=2025`、`early_stop=5`、`beam_size=30` 和 `topk_list=[5,10,20]`。T5 为 4 层编码器和 4 层解码器，`d_model=128`、`d_ff=1024`、6 个头、`d_kv=64`、`dropout_rate=0.1`、`vocab_size=1025`、`max_len=20`，日志记录可训练参数为 4,590,848，运行设备为 NVIDIA L20。数据名是 Beauty，语义码来源为 `beauty-adamw-NvDKdu/Beauty_t5_rqvae.npy`。其它逐项配置见相应证据快照。

## 上游模板的八个扩展方向

| 上游条目 | 你可以怎么改 | 预期怎样验收 |
| --- | --- | --- |
| 1. Change the retriever | 用本地 SQLite 混合检索，或在上游工作流中配置 Elastic、Atlas、Pinecone。 | 重启后仍能命中同一资料。 |
| 2. Modify the embedding model | 用同一批资料和中文测试题比较替代 embedding。替换时重建索引，并让查询和文档用同一模型。 | 统计正确文档进入前 K 的比例，并记录索引和查询耗时。 |
| 3. Adjust search parameters | `hybrid_retrieval.py` 中的 `RECALL_K` 和 `TOP_K` 控制召回和返回数量，`MIN_DENSE_COSINE` 与 `MIN_BM25_SCORE` 控制联合拒答。 | 同时记录相关题命中率和无关题拒答率。 |
| 4. Customize response generation | 修改 `SYSTEM_PROMPT`，让回答呈现实验事实、参考建议和证据缺口，带日志行号与笔记名。 | 已知数值可回溯，缺失的测试分数不会被填造。 |
| 5. Change the language model | 把生成模型、思考模式及接口设置搬到显式配置，在同一问集对比。 | 观察准确性、引用覆盖、耗时与 token 用量。 |
| 6. Extend the graph | 增加比较前的口径检查节点，判断 split、K、样本范围和步数是否能对齐。 | 混合验证与测试、或混合 K 时，返回需对齐的信息。 |
| 7. Add new tools | 在 `examples/metrics_tool.py` 的指标工具之外，按需要加配置核对或同一步数横向比较的结构化工具。 | 计算 9766 步的指标差时，返回数值与原日志行号。 |
| 8. Modify prompts | 查询改写时保留运行编号、指标名及 K，并补上适合检索的同义词。答案提示明确引用来源。 | `NDCG@10` 在改写后保持 @10，回答可以引用正确说明。 |

上游 README 的部分示例写作 `src/retrieval_agent`，本次 checkout 源码在 `src/retrieval_graph`，当前定制入口在 `examples`。

可以对照两个尚未合并的上游提案。PR #12 增加 Ollama 聊天、embedding 提供器和 Elastic 的 Docker Compose，目标是把服务部署到本地。PR #9 将配置读取迁移到 LangGraph 的 `Runtime[Context]`，目标是让节点依赖与会随执行更新的 State 各用自己的接口。另有已合并的 MongoDB 改动使用共享集合与 `user_id` 预过滤，可以用来理解多用户索引。参考：[PR #12](https://github.com/langchain-ai/retrieval-agent-template/pull/12) · [PR #9](https://github.com/langchain-ai/retrieval-agent-template/pull/9) · [MongoDB 改动](https://github.com/langchain-ai/retrieval-agent-template/commit/77795a810fd3f712a49b3488e18ad2d33c849e81)
