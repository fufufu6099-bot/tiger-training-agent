# 数据划分、泄漏与评估协议

做序列推荐评估时，检查样本的划分顺序。训练、验证、测试的交互应符合实验定义，时间敏感任务需关注未来交互是否进入训练输入。归一化等需要拟合的预处理通常只在训练数据上拟合，再把同一个变换用于验证或测试。

验证和测试的分数差可能来自用户或物品分布、候选集合、样本难度或评估实现。先检查划分比例、过滤规则、负采样设置、K 和评估代码。仅凭分数差无法定位某一种成因。

定位结论时记录具体配置和证据出处。对来自文档的通用检查项标出参考文件，对尚待验证的机制标为假设。

参考：[scikit-learn 数据泄漏与预处理](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) · [RecBole 评估配置](https://recbole.io/docs/user_guide/config/evaluation_settings.html)