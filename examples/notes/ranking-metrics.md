# 推荐系统 Recall@K 与 NDCG@K

Recall@K 衡量前 K 个推荐中找回了多少相关物品。每个用户只有一个正例时，它相当于该正例是否命中的平均值。NDCG@K 还关注命中的位置，排得越靠前通常得分越高。两者都是越高越好，训练损失通常是越低越好。

定位最佳 checkpoint 时要写清 split、指标名和 K。例如按验证 NDCG@20 选择第几轮。报告同一轮的验证 Recall@20 和测试 NDCG@20 时，要保留清楚的标签。不同 K、数据划分、候选集合或负采样协议应独立报告。

查逐轮变化时，从日志取相邻轮的同一个指标。可以计算末轮减最佳轮的绝对差，明确它对应的实验与 split。比较百分比前先说明分母和记分单位。

参考：[RecBole 评估配置](https://recbole.io/docs/user_guide/config/evaluation_settings.html) · [TIGER 论文](https://arxiv.org/abs/2305.05065)