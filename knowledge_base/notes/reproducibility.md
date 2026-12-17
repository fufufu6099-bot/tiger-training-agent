# 实验复现与结果记录

同样配置下两次训练有差异时，记录 Python、框架、设备、代码版本、随机种子、数据划分、批次打乱和实际运行参数。保存逐轮指标、语义码产物的版本、选中 checkpoint 以及对应的评估命令。

评估一次重复是否一致，可以先对齐同一轮或同一步，比较相同 split 和 cutoff 的指标。路径或随机种子相同只说明配置表面一致，数据文件、预处理版本和运行时仍需要核对。多种子实验可报告均值与离散程度，同时保留每次运行的原始值。

参考：[PyTorch Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html) · [scikit-learn 常见陷阱](https://scikit-learn.org/stable/common_pitfalls.html)