# KNN 与 marginal-only readout-prevalence 基线

- 每个外层折仅计算训练实验中每个 readout 的阳性率 c_j。
- 所有测试 RNAi 条件使用同一条 c_j 排序；没有条件身份、条件特征、注释、邻居或任何 pair-specific 信息。
- 训练/测试 RNAi 条件分组、k 定义、macro/micro 汇总和 bootstrap 与完成的 KNN 运行一致。
- 精确相同 c_j 的 readout 仅按 WBID 字典序稳定打破平局，不读取测试标签。

完整数值见 `knn_vs_marginal_only.csv` 与 `summary_metrics.csv`。
