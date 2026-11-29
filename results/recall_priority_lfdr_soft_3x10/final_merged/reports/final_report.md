# 稀疏 Log2FC 二分类：recall 优先报告

## 数据与监督口径

- 唯一响应/标签来源：`cosineSimilarity_inputMat_stationery_metabolic.csv`。原始文件未修改。
- 标签：精确 0 为 0，其余非零值为 1；阳性率 1.153%。
- 连续训练目标：`Y = 1 - pmax(qvalue::lfdr(P_row), qvalue::lfdr(P_col)); P=2*(1-pnorm(abs(Z)))`；Wald 来源：`z_post_publication_normalized_wald_mat_full_matrix.WBID.csv`。
- Wald 源文件的物理轴先按 WBID 对齐并转为训练器的“扰动 × readout”轴；每个 inner-train、inner-val、outer-train、outer-test 分区独立重算 lfdr。只有训练分区的 Y 进入拟合，验证/测试 Y 仅作分区审计。
- Ridge 对 clip 后的 logit(Y) 做稀疏 L2 回归，预测时 sigmoid；KNN 借用训练折邻居的连续 Y 行；MLP/GNN 以连续 Y 计算 BCE warm-up 与 Focal-Tversky。
- 外层：3×10 分组 CV；同一 RNAi WBID 的全部实验列处于同一折。
- 分层：RNAi 条件平均阳性数的 zero/low/mid/high 分桶；分桶计数 {'zero': 604, 'low': 122, 'high': 121, 'mid': 121}。

## 核心指标（recall 优先）

宏观指标的 95% CI 为按 RNAi 条件重采样的 bootstrap（阳性 <5 的条件不计入 CI）；micro 指标采用各条件内分数百分位后合并排序。

| 模型 | recall@k(c=1) macro | recall@k(c=1) micro | precision@k(c=1) macro | precision@recall=0.90 | precision@recall=0.95 | k 定义 |
| --- | --- | --- | --- | --- | --- | --- |
| Ridge（soft-lfdr logit） | 0.155 [0.141, 0.169] | 0.058 | 0.128 [0.117, 0.139] | 0.039 [0.033, 0.046] | 0.036 [0.030, 0.042] | c × 训练折内同分桶期望阳性数 |
| KNN | 0.242 [0.218, 0.264] | 0.102 | 0.207 [0.184, 0.228] | 0.061 [0.052, 0.071] | 0.047 [0.040, 0.055] | c × 训练折内同分桶期望阳性数 |
| MLP | 0.071 [0.063, 0.080] | 0.016 | 0.059 [0.051, 0.068] | 0.034 [0.028, 0.040] | 0.033 [0.027, 0.039] | c × 训练折内同分桶期望阳性数 |
| GNN（注释 kNN 图） | 0.085 [0.074, 0.095] | 0.013 | 0.070 [0.061, 0.080] | 0.035 [0.030, 0.042] | 0.033 [0.027, 0.040] | c × 训练折内同分桶期望阳性数 |
| GNN（随机边对照） | 0.084 [0.077, 0.091] | 0.031 | 0.072 [0.065, 0.080] | 0.032 [0.026, 0.038] | 0.031 [0.025, 0.038] | c × 训练折内同分桶期望阳性数 |

该表是 recall–precision 权衡，不把 precision 与 recall 同时高作为承诺。完整 c=1/2/5 和 0.80/0.90/0.95/0.99 指标见 `summary_metrics.csv`。

## 模型选择与训练

- 神经模型先进行 4 epoch capped-weight BCE 热身（权重上限 15），随后使用 FN 权重更高的 Focal Tversky（α 搜索 0.60–0.85；γ 搜索 1.0/1.5/2.0）。仅完成至少 12 个 Focal epoch 后，才允许 checkpoint 选择或 patience early stopping。
- 每个神经 batch 固定每个阳性条件 4 个正例、60 个负例；额外全负条件仅用于保持假阳性压力。
- 内层验证首先比较 `recall@k(c=5)` 是否达到 0.90，满足者中再取 precision@k(c=5) 更高者；若没有候选达到 0.90，取召回最高者并记录在超参日志。
- 可选 pairwise 排序层只在第一轮出现“c=5 覆盖较好、c=1 早排较差”时启动，且在 warmup 后从 0 退火。

## 图与可追溯文件

- `macro_pr_curve_records.csv`：每折、每模型的条件宏平均 PR 工作点，从 recall=0.00 到 1.00、步长 0.05；`figures/macro_pr_curve_*.png` 为其图形。
- `figures/pr_curve_full.png`：pooled-pair 描述性 PR 曲线；`figures/pr_curve_recall_0p8_to_1p0.png`：高召回区间放大。
- `hyperparam_search_log.csv`：每组内层候选的完整指标；`selected_hyperparameters.csv`：最终选择；`splits/`：全部分组切分。
- `ridge_feature_coefficients_*.csv`：GO/WormCat/WormPath 可解释系数排序。

## 已知局限性

- 稀疏硬标签的负类仍可能混有检验功效不足的真实响应；lfdr 连续目标缓解了边界样本的硬切分，但不是完整的 PU-learning 校正。
- precision 是次要指标：为减少漏检而优化时，更多假阳性是预期代价。应根据下游验证能力在 c=1/2/5 曲线上选择工作点。
- 阳性少于 5 的条件保留在 micro 分析和附录中，但不进入 macro CI，避免把极不稳定的条件当作精确估计。
- GNN 的边来自相同 GO/WormCat/WormPath 注释的 kNN 图，并非独立生物网络，存在特征信息重复导致泛化高估的风险；随机边对照用于量化该风险。

## 选择的超参数

见 `selected_hyperparameters.csv`；所有候选均已保留在超参搜索日志中。
