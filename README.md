# Worm Perturb-Seq (WPS) — 分析代码与派生数据

本仓库是 **Worm Perturb-Seq** 数据集上的建模与评估工作快照（私有，仅协作用）。

- **原始数据出处**：Zhang H.#, **Li X.#**, Song D., Yukselen O., Nanda S., Kucukural A.,
  Li J.J., Garber M., Walhout A.J.M.
  *Worm Perturb-Seq: massively parallel whole-animal RNAi and RNA-seq.*
  **Nature Communications (2025)**, article 41467_2025_60154.
  - 数据归档：<https://doi.org/10.5281/zenodo.15223779>
  - 参数优化输出：<https://doi.org/10.5281/zenodo.15236858>
- **本仓库的贡献**：派生软标签（lfdr）、GO/DAG 注释嵌入、多模型对比、渐进式 stacking 与嵌套验证。

## 目录结构

```
.
├── *.py, *.R                  # 训练/评估/绘图脚本（24 个 py + 1 个 R）
├── worm_go/                   # GO 本体 + C. elegans GAF 注释
├── wormcat/                   # WormCat 四组织分类
├── wormpath/                  # WormPath 四级基因集、iCEL 基因表
├── esm/                       # ESM-C 600M 嵌入构建脚本与报告（数据库不入库）
├── logs/                      # 训练日志
├── results/                   # 19 个实验目录：指标表、配置、PR 曲线、报告
├── rdata_metaDataTable_RNAiID_WBID.csv   # RNAi 元数据
└── *NTP67.csv                 # NTP 对照矩阵（小）
```

## 数据矩阵的形状

`z_post_publication_normalized_wald_mat_full_matrix.WBID.csv` 是 **9491 读出基因 × 1013 RNAi 条件**
（行 = 读出基因，列 = 扰动）。代码统一转置成 `RNAi × 读出基因` 再建模。

## 软标签怎么来的

`compute_lfdr_soft_labels_from_binary.R`：Wald z 取双侧 p，沿行与沿列分别用 `qvalue::lfdr`
估局部 FDR，取 `Y = 1 - max(row_lfdr, col_lfdr)`。训练/测试分区分别估计，不跨区共享。

## 评估口径

**新结果统一用 [`EVAL_PROTOCOL.md`](EVAL_PROTOCOL.md) / `eval_protocol.py`（相对 marginal 的 ΔAP，含打乱对照）。** 下文及 `results/` 中的旧数字口径各异，互不可比。

## 主结论（旧口径，`results/stack_progressive_v1/go_nogo_log.md`）

> ⚠️ 其中 stack 的 +0.0026 小于嵌套审计的偏差 0.0053，且是从多个候选里挑出的最优者，不应视为已确立的结论。

- Stage 1 **GO**：`geo3_knn_mlp_svd_ridge` 配对 ΔAP **+0.0026**（95% CI 0.00086–0.00431）
- Stage 2 **NO-GO**：特征集 F1 ΔAP **-0.0049**，跳过 GBM
- 严格嵌套审计：嵌套 0.424251 vs 非嵌套 0.429590，差 -0.0053（< 0.01 阈值，保留非嵌套）
- oracle 天花板 0.382977（高可靠复发目标）：Ridge 94.0%，最终 Geo3 93.5%

## 未入库的大文件

见 `MANIFEST.md`。原始矩阵（约 1 GB）、read counts Rdata（889 MB）、ESM 嵌入 sqlite（154 MB），
以及 results 下的 `.pt/.npz/.npy/.bin`（2578 个，8.4 GB）均未入库，可从 Zenodo + 仓库脚本重建。

## 已修复的问题（2026-11-29）

1. **伪重复导致 CI 偏窄**：旧 `summary_metrics.csv` 把 20 次 repeat × 10 fold = 200 次评估
   当独立样本算 SEM，实际 CI 宽度只有真实值的 **~0.2 倍**（偏窄约 5 倍）。
   现已改为：每个 RNAi 基因先在其所有 repeat 上取均值（n≈1013），再对基因做 cluster bootstrap。
   - 代码：`train_go_mlp_wald.py::summarise_results`
   - 已有结果重算：`recompute_ci.py` → `summary_metrics_corrected.csv`（含旧/新 CI 对照列）
2. **报告快照会泄露测试集**：`--trend-every` 原先默认把 test 指标写盘。
   现改为默认只记 `training_huber` / `validation_huber`；要恢复旧行为必须显式加
   `--unsafe-test-trends`，该开关的 help 与函数注释都标注了泄露风险。

> 历史目录里已生成的 `mlp_epoch_trends.csv` 仍含 test 指标，**不要**用它挑 epoch。

## 引用

```bibtex
@article{zhang2025worm,
  title   = {Worm Perturb-Seq: massively parallel whole-animal RNAi and RNA-seq},
  author  = {Zhang, Hefei and Li, Xuhang and Song, Dongyuan and Yukselen, Onur and
             Nanda, Shivani and Kucukural, Alper and Li, Jingyi Jessica and
             Garber, Manuel and Walhout, Albertha J. M.},
  journal = {Nature Communications},
  year    = {2025},
  doi     = {10.1038/s41467-025-60154-1}
}
```

> 文章号请以 Zenodo 记录与 `41467_2025_60154_MOESM5_ESM.xlsx` 为准核对。


---

[![](https://img.shields.io/badge/powered_by-dsh-4D6BFE?style=flat-square&logo=deepseek&logoColor=white)](https://github.com/deepseek-ai/deepseek-harness)
