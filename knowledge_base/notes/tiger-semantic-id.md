# TIGER 的 RQ-VAE、语义 ID 和下游推荐

TIGER 先把物品表示量化成多级语义 ID，再训练序列到序列模型，根据用户交互历史生成下一个物品的语义 ID。排查时确认三个阶段的来源：物品 embedding、RQ-VAE checkpoint 和编码导出产物，下游必须读取预期的语义码文件。

RQ-VAE 日志可能记录训练损失、重建损失和碰撞率。导码时还可能报告另一阶段的初始碰撞率、唯一编码数和输出形状。区分计算时间点、样本数量和碰撞处理方法，再比较两个数值。量化损失更低或唯一编码更多，可以作为排查信号，下游 Recall/NDCG 仍要单独测量。

对于同一数据集上的两次推荐训练，先核对是否使用同一份语义码、相同的 ID 与物品映射、相同的验证划分和 beam 搜索设置。

参考：[Recommender Systems with Generative Retrieval](https://arxiv.org/abs/2305.05065)