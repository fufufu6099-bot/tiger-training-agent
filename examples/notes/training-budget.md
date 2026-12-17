# 最大步数、轮次与训练耗时

Epoch 描述数据完整迭代，optimizer step 描述更新参数的次数。梯度累积、分布式训练与截断预算会让 batch 数和 optimizer step 的关系发生变化，以日志中实际记录的更新次数为准。

同时存在 `max_steps` 和 `num_epochs` 时，检查逐轮累计步数、末轮步数和停止日志。相邻两轮的累计步数之差能显示末轮是否只走了部分更新。早停是另一条停止机制，单次不改善的计数与触发阈值要分开看。

从时间戳估算耗时时，记清边界。例如从训练损失打印到验证结果打印的壁钟间隔。验证、测试、存盘和 GPU 调度可能占用不同时间，分段记录后再比较训练吞吐。

参考：[PyTorch 优化器与梯度更新](https://docs.pytorch.org/docs/stable/optim.html) · [Keras EarlyStopping](https://keras.io/api/callbacks/early_stopping/)