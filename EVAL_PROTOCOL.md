# 唯一评估协议（2026-11-29 起）

此前的指标随实验更换（二值 focal、lfdr 软标签、dualFDR c=0.5、可靠度加权），数值互相不可比。
**自此，新结果一律用 `eval_protocol.py`**；旧结果保留，但标注为"口径不同"，不得与本协议数字混比。

| 项 | 规定 |
|---|---|
| 标签 | `cosineSimilarity_inputMat_stationery_metabolic.csv`，非零 → 1。固定外部标签，不随折重估 |
| 切分 | 按扰动基因 WBID 分组的重复 K 折（默认 3×10），代码内断言训练/测试无 WBID 重叠 |
| 基线 | marginal：训练条件中各读出基因的阳性率 |
| 主指标 | 阳性数 ≥10 的留出条件上，模型 AP − marginal AP；各重复先按条件取均值，再对条件取均值 |
| 次指标 | R-precision：取每个条件的真实阳性数 n，看前 n 个预测的精度。它要求模型给出对的"数量"，不能只靠排序好看（Virtual Cell Challenge 2026 中冠军多报了 10 倍以上的 DE 基因，AP 类指标看不出） |
| 区间 | 对条件做 bootstrap 95% CI（本矩阵 WBID 唯一，条件即独立单位） |
| 敏感性 | 同时报告阈值 5 与 20 |
| 超参 | 固定（k=31，ridge α=10），不在留出折上调参，不事后扩展网格 |
| 泄露对照 | `--shuffle-control`：把注释在条件间打乱。任何模型此时仍优于 marginal 即视为泄露 |

为什么只看阳性数 ≥10 的条件：1011 个条件中 627 个没有任何阳性，AP 无定义；仅 330 个满足 ≥10。

## 首次结果（GO 注释特征，3×10）

| 模型 | ΔAP vs marginal (≥10 阳性, n=330) | 95% CI | 打乱对照 ΔAP |
|---|---|---|---|
| kNN | +0.0526 | [+0.039, +0.068] | −0.056 |
| Ridge | +0.0508 | [+0.039, +0.064] | −0.040 |

marginal 的 AP 为 0.2006，R-precision 为 0.2225。次指标 ΔR-precision：kNN +0.0443 [0.031, 0.059]，Ridge +0.0467 [0.036, 0.059]；打乱对照 −0.054 / −0.034。阈值 5 / 20 下结论一致（见 `results/eval_protocol_v1/summary_main.csv`）。
kNN 与 Ridge 之间无可分辨差异。

## 复现

```bash
python eval_protocol.py                    # 主评估
python eval_protocol.py --shuffle-control  # 泄露对照
```

## Hurdle（先判断有无响应，再排序）的检验

`eval_protocol.py` 现含三个"只用响应条件训练"的变体（`marginal_resp` / `knn_resp` / `ridge_resp`，响应条件 = 训练折内阳性数 ≥5，事先固定）和条件层 gate-AUC（`gate_auc_*.json`）。

| 结果 | 数值 |
|---|---|
| gate-AUC（仅 GO 特征，阳性数 ≥1） | 0.730 [0.698, 0.760]；打乱对照 0.525 [0.492, 0.562] |
| gate-AUC（阳性数 ≥10） | 0.728 [0.694, 0.760]；打乱对照 0.513 [0.475, 0.549] |
| 条件内 ΔAP：knn_resp / ridge_resp | +0.0470 / +0.0501（对比 knn / ridge：+0.0526 / +0.0508）→ **无增益** |

条件内指标**看不到 gate 的作用**：gate 对同一条件内所有读出基因是同一个常数，不改变排序；`marginal_resp` 与 `marginal` 排序完全相同（ΔAP 恒为 0 是预期的健全性检查）。gate 的价值只能在跨条件的指标里体现。

探索性（`explore_hurdle_pooled.py`，全部测试配对上的 pooled AP，含无响应条件；30 次折评估相关、无 CI，仅描述）：

| 方法 | pooled AP |
|---|---|
| marginal | 0.048 |
| gate × marginal | 0.085 |
| kNN | 0.119 |
| gate × kNN（hurdle） | 0.126 |
| 完美 gate × kNN（上界） | 0.167 |

## 已知缺口

- **没有重复实验归一化的 skill 分数**（Arc 的 0=均值、1=重复实验尺度）。稀疏二值矩阵里重复已合并，原始 Wald/dualFDR 矩阵不在仓库中，无法在本标签上构造重复上限。旧的 oracle 比值（`stack_progressive_v1`）是软标签口径，且按可靠度分层差别很大（mid 层 kNN 仅达 oracle 的 52%，high 层 92%），不能直接挪用。

## 尚未覆盖

MLP / GNN / ESM 特征 / 响应列画像 kNN 未纳入本协议；加入时须沿用同一脚本、同一切分、固定超参。
