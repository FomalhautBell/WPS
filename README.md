# Worm Perturb-Seq (WPS) — 预测哪些基因会响应一次 RNAi 扰动

本仓库是 **Worm Perturb-Seq** 数据集上的建模与评估工作（私有，仅协作用）。核心问题只有一个：

> 给定一个**没见过的** RNAi 扰动基因，凭它的注释（GO、基因描述文本、通路等），能多好地预测整个转录组里**哪些读出基因会被调用为差异表达**？

**先读 [`EVAL_PROTOCOL.md`](EVAL_PROTOCOL.md) 的"结果总览"一节**：它是这个仓库的结论本体，含"站得住的发现"和"检验过的阴性结果"两张表。
仓库里更早的脚本和结果（`train_*`、`evaluate_*`、`results/` 里不带 `eval_` 前缀的目录）用的是**旧口径**，数字**不能**与新协议混比，见下文"旧管线"。

- **原始数据**：Zhang H.#, **Li X.#**, Song D., Yukselen O., Nanda S., Kucukural A., Li J.J., Garber M., Walhout A.J.M.
  *Worm Perturb-Seq: massively parallel whole-animal RNAi and RNA-seq.* **Nature Communications (2025)**.
  数据归档 <https://doi.org/10.5281/zenodo.15223779>，参数优化输出 <https://doi.org/10.5281/zenodo.15236858>。

## 结论速览

评估口径：dualFDR<0.05 的 DE 调用；只统计 ≥10 个调用的留出构建体（314 个 WBID）；指标是相对 marginal（训练集里各读出基因的阳性率，不看扰动）的 **ΔAP**；marginal 的 AP 为 **0.199**。

1. **条件信息有用，但增量不大。** 凭 GO 注释的 kNN/Ridge 比 marginal 高约 **+0.06 AP**，对标签口径、阈值、被检验基因、身份 QC 都稳健，打乱对照为负（无泄露）。
2. **最好的做法很朴素**：用基因描述的**文本嵌入相似度**挑邻居，对全体训练扰动做"相似度³加权平均"，约 **+0.073**（事先声明的网格）；再加 WormPath 通路层级作为核，约 **+0.087**（边缘显著，净增益约 +0.008）。复杂模型没有赢。
3. **绝大多数"合理的"改进都没有净增益**：蛋白语言模型、SAE、读出基因侧特征、可靠度加权、iCEL 与 STRING 网络（富集是真的，但冗余）、读出基因低秩/模块、扰动模块去噪、拉普拉斯平滑……完整清单见 `EVAL_PROTOCOL.md`。
4. **这份数据本身复现很差**：同一基因的两个独立构建体，z 的相关只有 0.26，调用只有 31% 重合；模型已走完 marginal→"另一个构建体"差距的约 72%（仅 18 个 WBID，区间很宽）。**基因级 AP 继续往上推的空间很小。**
5. **响应矩阵不是低秩的**（有效秩约 100–200），可预测的那部分响应是**基因特异**的：沿读出基因方向做低秩投影或模块平均都会变差。
6. **PIE（Arc）没有被忠实测试**：接线后在 PIE 自己的主场数据上阳性对照就没过（AUPRC 0.12，随机 0.09，应为 0.4–0.5），所以线虫上的数字作废，不能写成"PIE 不适用"。

## 评估协议（`eval_protocol.py`）

| 项 | 规定 |
|---|---|
| 标签 | `dualFDR < 0.05` 为调用，NaN 记为未调用（阈值经作者口头确认，非书面出处）；敏感性：`portal`（FDR<0.1 且 \|log2FC\|≥log2 1.5）、`cos`（稀疏掩码矩阵） |
| 单位 | 矩阵的一列 = 一个 RNAi **构建体**，**按原始表头的 WBID 命名**（37 个 WBID 有多个构建体；pandas 会把重名列静默改成 `X.1`，千万别用） |
| 切分 | 按 WBID 分组的 3×10 折，代码内断言训练/测试无 WBID 重叠 |
| 指标 | 留出构建体上 AP − marginal AP，先按构建体、再按 WBID 平均；95% CI 按 WBID 聚类 bootstrap。次指标 R-precision |
| 调参 | 固定超参，或网格事先写死、仅在**训练构建体**内部做 5 折 WBID 分组的内层 CV；网格事后扩展必须单列并标注 |
| 泄露对照 | `--shuffle-control`：把特征在构建体间打乱。调过参的变体在乱特征下会收缩向 marginal，所以要看**净值 = 真实差 − 打乱差** |

## 数据（`data/`）

| 文件 | 内容 |
|---|---|
| `z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz` | EmpirDE 的 dualFDR（9491 读出基因 × 1013 构建体，约 29% 为 NaN=未检验） |
| `z_post_publication_normalized_wald_mat_full_matrix.WBID.csv.gz` | 噪声校准后的 Wald z（对照 NTP 的 sd≈0.95） |
| `cosineSimilarity_inputMat_stationery_metabolic.csv.gz` | 稀疏掩码矩阵：`FDR<0.1 且 \|log2FC\|≥log2(1.5)` 的严格子集 |
| `iCEL1314.json` | 线虫代谢网络模型（WormFlux） |
| `string_6239_v12_wbgene_min400.tsv.gz` | STRING v12.0 线虫互作（分数≥400，按 WBGene 合并，由 `build_string_genes.py` 生成） |
| `rdata_metaDataTable_RNAiID_WBID.csv` | RNAi 元数据（身份 QC、empty-vector 对照） |

其余矩阵与口径说明见 [`data/README.md`](data/README.md)。未入库的大文件（read counts `.Rdata` 889 MB、ESM 嵌入 sqlite 154 MB 等）见 [`MANIFEST.md`](MANIFEST.md)。
`worm_go/`（GO 本体 + 线虫 GAF）、`wormcat/`、`wormpath/`（WormPath 四级通路、iCEL 基因表）、`esm/`（ESM-C 脚本与**两份文本嵌入** `text_emb.npz`、`text_emb_qwen.npz`）是特征来源。

## 复现

```bash
pip install numpy scipy pandas scikit-learn xlrd        # xlrd 读 WormPath 的 .xls
python eval_protocol.py                                 # 主评估：GO 的 kNN/Ridge，约几分钟
python eval_protocol.py --shuffle-control               # 泄露对照
python eval_kernels.py                                  # 文本核/多核岭回归/加权邻居迁移（可加 --grid v2）
python eval_tree.py                                     # WormCat / WormPath 层级核
python eval_icel.py                                     # iCEL 网络（--betas 2,5,10,20,50 为粗尺度扩展）
python eval_string.py                                   # STRING 网络
python eval_magnitude.py                                # 幅度目标与重复构建体上限
python eval_pert_modules.py                             # 扰动侧模块去噪
python eval_laplacian.py                                # 正则化拉普拉斯核
```

每个脚本都支持 `--shuffle-control`，输出在 `results/eval_*_dualfdr[_shuffle]/`（含逐构建体表、选中的超参、配置 JSON）。已有结果不会被覆盖，除非加 `--overwrite`。
`explore_*.py` 是探索性分析（富集诊断、有效秩、模块层面预测等），**不带内层调参**，只用来理解结构。

## 目录地图

```
.
├── EVAL_PROTOCOL.md              # 结论本体：评估协议 + 总览 + 每个实验的详细记录
├── eval_protocol.py              # 协议：标签、切分、指标、kNN/Ridge/hurdle/双线性
├── eval_kernels.py  eval_tree.py  eval_icel.py  eval_string.py
├── eval_magnitude.py  eval_pert_modules.py  eval_laplacian.py     # 各"一个一个加"的单因素实验
├── icel_graph.py  string_graph.py  laplacian_kernel.py  readout_modules.py   # 共享模块
├── noise_floor.py  NOISE_FLOOR.md   # 构建体层噪声底：调用数 ≥21 的推导与脚本
├── explore_*.py                  # 探索性分析
├── build_string_genes.py  build_text_emb.py  qwen_embed.py  pool_local.py  esm_features.py   # 特征构建
├── compare_*.py  paired_*.py     # 扰动侧特征对比（ESM、SAE、文本）
├── data/  worm_go/  wormcat/  wormpath/  esm/                     # 数据与注释
├── pie/                          # Arc PIE 的接线尝试与阳性对照（见 pie/README.md）
├── results/eval_*/               # 新协议的结果
└── train_*.py  evaluate_*.py  stack_*.py  results/其余目录  logs/     # 旧管线（见下）
```

## 旧管线（口径不同，仅作历史记录）

`train_*.py`、`evaluate_*.py`、`stack_progressive_go_nogo.py` 与 `results/` 里不带 `eval_` 的目录是早期工作：
稀疏二值 focal、lfdr 软标签（`compute_lfdr_soft_labels_from_binary.R`）、dualFDR c=0.5、可靠度加权、MLP/GNN/DeepSets、渐进式 stacking 与嵌套审计。
它们用过不同的标签和指标，**绝对数值互相不可比，也不能和新协议比**。

- 那条线最终的 stack 结论 **ΔAP +0.0026（95% CI 0.0009–0.0043）小于嵌套审计的偏差 0.0053，而且是从多个候选里挑出的最优者，不应视为已确立的结论。**
- 在**新协议**下，旧管线里这些复杂模型没有被重新评估；已在新协议里比较过的有 kNN/Ridge、双线性、hurdle、ESM 融合等（见 `EVAL_PROTOCOL.md`）。
- `README_GO_MLP.md` 记录了 GO-MLP 训练的细节。

## 更正记录

1. **漏掉重复构建体（本仓库新协议的早期版本）**：37 个 WBID 的 43 个额外构建体被 pandas 改名为 `X.1`，分组断言对它们形同虚设，也拿不到注释。
   修正后 kNN 的 ΔAP 由 +0.0485 升到 +0.0606；此前"WBID 唯一"的说法是错的。
2. **伪重复导致 CI 偏窄（旧管线）**：旧 `summary_metrics.csv` 把 20 repeat × 10 fold = 200 次评估当独立样本，CI 偏窄约 5 倍；已改为先对每个基因在 repeat 上取均值再做 cluster bootstrap（`recompute_ci.py`、`recompute_ci_all.py`）。
3. **测试指标快照会泄露（旧管线）**：`--trend-every` 原先默认把 test 指标写盘，现默认只记 loss，需显式 `--unsafe-test-trends`；历史目录里的 `mlp_epoch_trends.csv` 仍含 test 指标，**不要**用它挑 epoch。
4. **"零响应条件是有意的负对照"没有依据**，已删除：真正的对照是 empty-vector 样本，不在这些列里；零响应构建体里混有 swap 身份 QC 的构建体（零调用 52% 对 38%），剔除后结果不变。
5. **"FDR<0.05 就是发表口径"没有书面证据**：作者门户导出用 FDR<0.1 且 FC>1.5（来自搜索摘要，未在论文方法部分核实）；主阈值保留 0.05 是因为作者口头确认。
6. 多处**事后修正**（β 网格按核尺度调整、配对先验的归一化 bug、STRING 核去掉自身项等）都记在 `EVAL_PROTOCOL.md` 对应小节里。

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

> 文章号请以 Zenodo 记录与 `data/41467_2025_60154_MOESM5_ESM.xlsx` 为准核对。


---

[![](https://img.shields.io/badge/powered_by-dsh-4D6BFE?style=flat-square&logo=deepseek&logoColor=white)](https://github.com/deepseek-ai/deepseek-harness)
