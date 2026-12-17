# 最佳轮、末轮和早停

训练损失下降、验证损失连续回升时，先检查训练集和验证集的划分、预处理及评估口径。这样可以判断观察到的差异是否支持过拟合迹象。比较最佳轮和末轮只能说明两个时间点的变化。判断持续多久，需要读中间的记录。

先确认 checkpoint 监控哪个验证指标。验证损失按最小值选，Recall@K 和 NDCG@K 按最大值选。报告最优验证轮次、该轮对应的测试结果、末轮验证结果。测试只在刷新最佳时出现的日志，末轮测试留空。

`patience` 或项目里的 `early_stop` 通常表示允许连续多少次监控指标不改善。区分配置值、日志中的计数、实际停止条件。检查是否已经达到训练步数或轮数上限，再判断是否由早停触发。

参考：[《动手学深度学习》泛化](https://zh.d2l.ai/chapter_linear-regression/generalization.html) · [Keras EarlyStopping](https://keras.io/api/callbacks/early_stopping/)