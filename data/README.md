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
| `z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz` | 9491 × 1013 | WBGene | 发表口径的 FDR（0–1，含 NaN）。**DE 调用 = FDR < 0.05** |
| `z_post_publication_log2FoldChange_raw_mat_full_matrix.WBID.csv.gz` | 9491 × 1013 | WBGene | DESeq2 原始 log2FC（未剪裁/未收缩） |
| `z_post_publication_log2FoldChange_raw_mat_full_matrix.csv.gz` | 9491 × 1109 | RNAi 构建体 | 同上，但按构建体键控（每个基因可能有多个构建体） |
| `z_post_publication_normalized_wald_mat_full_matrix.pre_RNAi_WBID.csv.gz` | 9491 × 1109 | RNAi 构建体 | RNAi 归一化前的 Wald 统计量 |
| `z_post_publication_normalized_wald_mat_full_matrix.NTP67.csv.gz` | 9491 × 67 | 对照 | 67 个 NTP 对照的 Wald 统计量（噪声尺度来源） |
| `z_post_publication_log2FoldChange_raw_mat_NTP67.csv.gz` | 9491 × 67 | 对照 | 同上，log2FC 版 |
| `cosineSimilarity_inputMat_stationery_metabolic.csv.gz` | 9491 × 1011 | WBGene | **稀疏掩码矩阵**：非零处 = 显著的 DE 调用，值为 raw log2FC；其余为 0 |
| `rdata_metaDataTable_RNAiID_WBID.csv` | 3708 行 | — | RNAi 元数据（RNAiID ↔ WBID、QC 标记、空载对照） |
| `41467_2025_60154_MOESM5_ESM.xlsx` | — | — | 论文补充表 |

## 两个关键口径

1. **`dualFDR` 是发表版**：EmpirDE 做两次检验（横向跨条件、纵向跨基因），取**保守**的那个合并；
   因此它和任何单路 FDR 重算都对不上，不要试图复现。
2. **`cosineSimilarity_…` 是分析便利版**：实测其非零值**逐元素等于** `log2FoldChange_raw`（corr 1.0000），
   只是把显著调用之外置零。与 `dualFDR < 0.05` 的 Jaccard 为 0.725，两个调用集合**互不嵌套**。

## 未收录

- `metabolicWPS_read_counts_dataset.Rdata`（889 MB）— 原始 read counts，体积过大，见 `../MANIFEST.md`
- `esm/worm_esmc600_gene_embeddings.sqlite`（154 MB）— 可由 `esm/build_worm_esmc600_embeddings.py` 重建
