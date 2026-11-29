# 唯一评估协议（2026-11-29 起）

此前的指标随实验更换（二值 focal、lfdr 软标签、dualFDR c=0.5、可靠度加权），数值互相不可比。
**自此，新结果一律用 `eval_protocol.py`**；旧结果保留，但标注为"口径不同"，不得与本协议数字混比。

| 项 | 规定 |
|---|---|
| 标签 | `cosineSimilarity_inputMat_stationery_metabolic.csv`，非零 → 1。固定外部标签，不随折重估 |
| 切分 | 按扰动基因 WBID 分组的重复 K 折（默认 3×10），代码内断言训练/测试无 WBID 重叠 |
| 基线 | marginal：训练条件中各读出基因的阳性率 |
| 主指标 | 阳性数 ≥10 的留出条件上，模型 AP − marginal AP；各重复先按条件取均值，再对条件取均值 |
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

marginal 的 AP 为 0.2006。阈值 5 / 20 下结论一致（见 `results/eval_protocol_v1/summary_main.csv`）。
kNN 与 Ridge 之间无可分辨差异。

## 复现

```bash
python eval_protocol.py                    # 主评估
python eval_protocol.py --shuffle-control  # 泄露对照
```

## 尚未覆盖

MLP / GNN / ESM 特征 / 响应列画像 kNN 未纳入本协议；加入时须沿用同一脚本、同一切分、固定超参。
