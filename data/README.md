# `data/` — 线虫 Perturb-Seq 矩阵

原始数据出处：Zhang H.#, Li X.#, et al. *Worm Perturb-Seq: massively parallel
whole-animal RNAi and RNA-seq.* Nature Communications (2025).
数据归档：<https://doi.org/10.5281/zenodo.15223779>

所有大文件均为 **gzip 压缩**。`pandas.read_csv("…csv.gz")` 会自动解压；
R 里用 `read.csv(gzfile("…csv.gz"))`。

## 矩阵清单

| 文件 | 形状 | 键 | 内容 |
|---|---|---|---|
| `z_post_publication_normalized_wald_mat_full_matrix.WBID.csv.gz` | 9491 × 1013 | WBGene | EmpirDE 校正后的 Wald 检验统计量，有正负（约 −34 … +114） |
| `z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz` | 9491 × 1013 | WBGene | EmpirDE 的 dualFDR（0–1，含约 29% 的 NaN，即未检验的配对）。DE 调用阈值为 **FDR < 0.05**（作者口头确认，非书面出处）；门户导出另用 FDR < 0.1 & FC > 1.5，见下 |
| `z_post_publication_log2FoldChange_raw_mat_full_matrix.WBID.csv.gz` | 9491 × 1109 | WBGene 或构建体 | DESeq2 原始 log2FC（未剪裁/未收缩） |
| `z_post_publication_log2FoldChange_raw_mat_full_matrix.csv.gz` | 9491 × 1109 | RNAi 构建体 | 同上，但按构建体键控（每个基因可能有多个构建体） |
| `z_post_publication_normalized_wald_mat_full_matrix.pre_RNAi_WBID.csv.gz` | 9491 × 1109 | RNAi 构建体 | RNAi 归一化前的 Wald 统计量 |
| `z_post_publication_normalized_wald_mat_full_matrix.NTP67.csv.gz` | 9491 × 67 | 对照 | 67 个 NTP 对照的 Wald 统计量（噪声尺度来源） |
| `z_post_publication_log2FoldChange_raw_mat_NTP67.csv.gz` | 9491 × 67 | 对照 | 同上，log2FC 版 |
| `cosineSimilarity_inputMat_stationery_metabolic.csv.gz` | 9491 × 1011 | WBGene | **稀疏掩码矩阵**：非零处 = 显著的 DE 调用，值为 raw log2FC；其余为 0 |
| `iCEL1314.json` | 2230 反应 / 1533 代谢物 / 1314 基因 | WBGene | 线虫代谢网络模型 iCEL1314（COBRA JSON）。来源：<https://wormflux.umassmed.edu/Downloads/iCEL1314.json>，2026-11-29 取得；`wormpath/` 的通路层级与 `iCELgenes.csv` 来自同一站点 |
| `string_6239_v12_wbgene_min400.tsv.gz` | 619,067 基因对 / 15,133 基因 | WBGene | STRING v12.0 线虫（taxon 6239）互作，`combined_score ≥ 400`，同工型按基因合并取最大分数（`build_string_genes.py` 生成）。来源：`stringdb-downloads.org/download/protein.links.v12.0/6239.protein.links.v12.0.txt.gz`，2026-11-29 取得；原始 60 MB 文件未入库。STRING 蛋白与 WBGene 一一对应（0 个歧义），覆盖 99.9% 的扰动基因、98.3% 的读出基因 |
| `rdata_metaDataTable_RNAiID_WBID.csv` | 3708 行 | — | RNAi 元数据（RNAiID ↔ WBID、QC 标记、空载对照） |
| `ctrl_expression_427.csv.gz` | 39,575 行 | WBGene | **427 个空载对照**的基线表达（log1p CPM 均值），由 `pie/build_knockdown.py` 从原始 read counts 生成 |
| `knockdown_by_construct.csv` | 968 行 | WBGene + RNAiID | 每个构建体**靶基因自身的敲低倍数**（`target_log2fc`）。**DE 矩阵里没有这个量**：靶基因自己的 cell 被掩掉（矩阵里中位 −0.015、仅 5.8% 低于 −0.5）；这里从原始 counts 重算，中位 −1.48、64.5% 低于 −1 |
| `cao_tissue_expression.csv` | 20,271 × 28 | WBGene | **Cao et al. 2017 全虫单细胞图谱**按细胞类型汇总的 log1p CPM（30,515 个细胞 / 28 类）。**注意：L2 幼虫期，与 WPS 的 gravid adult 阶段不匹配**，见 `../ABSTENTION_AND_POWER.md` |
| `cao_tissue_expression_970.csv` | 969 × 28 | WBGene | 同上，只保留 970 个扰动基因 |
| `coexpr_compendium_median.npy` | 970 × 970 | 行/列顺序见 `coexpr_genes.csv` | **重建的 Walhout 式共表达矩阵**：466 个 SPELL 公开数据集 → 过滤（≥10 条件、≥100 基因）→ 每集 z 标准化 → 209 个可用 → 两两 Pearson 的**中位数**。对角为 1，对称 |
| `coexpr_genemania41.npy` | 970 × 970 | 同上 | **GeneMANIA 线虫共表达网络**（41 个独立研究，86,309 对基因）加权的加权邻接和，对称；稀疏散布，度中位数 60 |
| `coexpr_genes.csv` | 970 × 1 | `wbgene` | 上面两个矩阵的行/列顺序（排序后的 970 个扰动基因） |
| `rewiring_gep_genes.csv` | 9,414 × 4 | `wbgene` | **44 个转录程序的定义**：每个 DEG 属于哪个程序（`program`），附带 `cluster`（153 个原始簇）与基因名。来源：REWIRING（Li et al., Nature 2025, s41586-025-08636-5）Supplementary Table 6 |
| `rewiring_gep_programs.csv` | 153 × 6 | `cluster` | 153 个簇 → 44 个程序的映射，含 `n_genes`、富集条目、`curated_tissue`。来源：同上 Table 7 |
| `rewiring_perturbation_clusters.csv` | 385 × 8 | `rnai_id` | 385 个有响应（N_DE ≥ 5）的扰动 → 簇/程序；**只有 110 个落进 44 个程序**。来源：同上 Table 5 |
| `rewiring_program_activity.csv` | 1,109 × 44 | `construct`(矩阵列名) | **扰动 × 44 程序活性**：每个构建体在其所属程序基因集上的 log2FC 均值（全部 1,109 个构建体，含 NHR 与对照） |
| `rewiring_program_activity_metabolic.csv` | 888 × 44 | 同上 | 888 个代谢构建体，849 个不同的 WBID 字符串，其中一个为复合标识 |
| `rewiring_program_activity_z.csv` | 1,109 × 44 | 同上 | 每个程序按构建体 z 标准化后的版本 |
| `rewiring_program_activity_constructs.csv` | 1,109 × 8 | `rnai_id` | 原始构建体键、活动表行名、WBID 与注释 |
| `rewiring_annotations.csv` | 971 × 7 | `wbgene` | 从 d35a929 版构建体表保留的 REWIRING Table 1 基因级注释及单构建体响应记录 |
| `icel_gpr_reactions.csv` | 1,094 × 8 | `rxn_id` | iCEL1314 有 GPR 的反应：规则字符串、基因数、是否有多重同工酶、最大复合物大小 |
| `icel_gene_groups.csv` | 1,033 × 4 | `group_id`(+`kind`) | 由 GPR 解析出的 **499 条同工酶组**（OR 分支）与 **534 个复合物组**（AND 分支，最大 32 个亚基） |
| `icel_flux_coupling_pairs.csv` | 6,413 × 7 | `rxn_i`+`rxn_j` | **通量耦联反应对**：对共享代谢物（hub<100）的活性反应对做 LP 检验（强制 v_i=0 后 v_j 的最大通量是否为 0）。1,615 对完全耦联，4,798 对单向耦联 |
| `icel_flux_coupled_reactions.csv` | 2,230 × 5 | `rxn_id` | 每个反应的通量耦联模块 ID 与模块大小；1,190 个反应落在 374 个模块里（最大 78 个反应） |
| `icel_flux_coupled_genes.csv` | 1,640 × 4 | `wbgene` | 758 个基因映射到耦联模块（经 GPR） |
| `41467_2025_60154_MOESM5_ESM.xlsx` | — | — | 论文补充表 |

## 程序活性与构建体身份

在仓库根目录运行 `python build_program_activity.py`。脚本核对两份构建体矩阵表头，以原始列位置连接 WBID 和 RNAi 键。`construct` 保留活动表行名，带 .1、.2 的行名仅用于查表。重复基因只共享基因级注释。构建体级响应在有唯一记录时取自 Table 1 的归档字段，或按 RNAi 键匹配 `rewiring_perturbation_clusters.csv`（Table 5）。37 条带 WBID 的记录缺少可核实的构建体级标签，响应标志与调用数留空。无 WBID 的行也保留缺失值。

导出的活动值是平均 log2FC。程序评估直接从 Wald z 构建目标。后者仅使用与 dualFDR 对齐的 1,013 个构建体，不含复合标识 `WBGene00008514/WBGene00303021`，其中代谢组有 848 个 WBID。

## 关键口径

1. **`dualFDR` 是 EmpirDE 的 FDR**：做两次检验（横向跨条件、纵向跨基因），取**保守**的那个合并，
   因此和任何单路 FDR 重算都对不上。NaN = 未检验，不等于不显著。
2. **`cosineSimilarity_…` 是 dualFDR 与 log2FC 过滤后的稀疏掩码**：非零值逐元素等于 `log2FoldChange_raw`
   （最大差 9e-7）。它的非零集合是 `FDR < 0.1 且 |log2FC| ≥ log2(1.5)` 的**严格子集**
   （cos 独有 0 个，该规则多出 5,607 个，还有一个未识别的额外过滤），因此与 `FDR < 0.05` 的调用集合
   互不嵌套（Jaccard 0.725），但与 `FDR < 0.1 & FC ≥ 1.5` 是单向嵌套的。
   作者的 WPS 门户导出 DEG 表用的也是 FDR < 0.1、fold change > 1.5（来自搜索摘要，**未在论文方法部分核实**）。
3. **同一基因可有多个 RNAi 构建体**：矩阵列是构建体，37 个 WBID 有多列（共 43 个额外列）。
   `pandas.read_csv` 会把重名列静默改成 `X.1`，按列名分组会漏掉它们；请用原始表头（见 `eval_protocol.py::read_matrix`）。

## 未收录

- `metabolicWPS_read_counts_dataset.Rdata`（889 MB）— 原始 read counts，体积过大，见 `../MANIFEST.md`
- `esm/worm_esmc600_gene_embeddings.sqlite`（154 MB）— 可由 `esm/build_worm_esmc600_embeddings.py` 重建
