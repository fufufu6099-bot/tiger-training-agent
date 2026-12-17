# 比较两次训练前先核对评估口径

一张可复查的对比表至少包含运行编号、数据名与划分、语义码产物、验证指标和 K、训练步数、随机种子以及每次最优验证事件。候选集、是否使用负采样、推理解码设置和筛除无效候选的方式也会影响排名指标。

预算不一样时，优先对齐相同 optimizer step 或 epoch，再补充各自的全程最佳。多个变量同时变化时，可以报告观察到的分数差，再指出需要做哪个单变量对照来解释原因。

日志只记录到了部分训练时，分别写明最后出现的轮次和最后有完整验证的轮次。某轮未记测试指标时使用空值，报告对应验证选出的 checkpoint 的测试结果。反复查看测试结果会引入选择偏差，调参决策应以验证集为依据。

参考：[scikit-learn 常见陷阱](https://scikit-learn.org/stable/common_pitfalls.html) · [RecBole 评估配置](https://recbole.io/docs/user_guide/config/evaluation_settings.html)