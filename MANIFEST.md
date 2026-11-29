# 未入库文件清单

以下文件因 GitHub 单文件 100 MB 限制或体积原因未纳入版本库。
全部位于原工作目录 `/root/WPS/`（已迁移至本机 `migration/WPS/`）。

## 已入库（压缩后放在 `data/`）

| 文件 | 原始大小 | gzip 后 | 形状 |
|---|---|---|---|
| `z_post_publication_normalized_wald_mat_full_matrix.WBID.csv.gz` | 166.4 MB | 76.9 MB | 9491 × 1013 |
| `z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz` | 124.3 MB | 24.2 MB | 9491 × 1013 |
| `z_post_publication_log2FoldChange_raw_mat_full_matrix.WBID.csv.gz` | 181.8 MB | 81.8 MB | 9491 × 1013 |
| `z_post_publication_log2FoldChange_raw_mat_full_matrix.csv.gz` | 181.8 MB | 81.8 MB | 9491 × 1109（构建体键） |
| `z_post_publication_normalized_wald_mat_full_matrix.pre_RNAi_WBID.csv.gz` | 182.2 MB | 84.2 MB | 9491 × 1109（构建体键） |
| `*_NTP67.csv.gz` ×2 | 22.3 MB | 10.1 MB | 9491 × 67 |
| `cosineSimilarity_inputMat_stationery_metabolic.csv.gz` | 37.4 MB | 0.9 MB | 9491 × 1011（稀疏） |

合计约 **360 MB 原始 → 360 MB 压缩后入库**，全部来自 Zenodo 归档 `10.5281/zenodo.15223779`。
详见 `data/README.md`。

## 仍未入库

| 文件 | 大小 | 原因 / 重建方式 |
|---|---|---|
| `metabolicWPS_read_counts_dataset.Rdata` | 888.8 MB | 原始 read counts，体积过大；Zenodo 归档可取 |
| `esm/worm_esmc600_gene_embeddings.sqlite` | 153.8 MB | 超单文件限制；`esm/build_worm_esmc600_embeddings.py` 重建 |

## 二值结果文件

`results/**` 下的 `.pt` / `.npz` / `.npy` / `.bin`：**2578 个，合计 8.4 GB**
（模型检查点、OOF 分数矩阵、软标签缓存）。

这些文件对应的**指标表、配置 JSON、PR 曲线数据与图**均已入库，可直接复现结论。

## 已入库的轻量数据

- `worm_go/`（30.7 MB obo + 2.5 MB GAF）
- `wormcat/`（12 MB）、`wormpath/`（120 KB）
- `cosineSimilarity_inputMat_stationery_metabolic.csv`（37.4 MB，代码中声明不使用，保留备查）
- `*NTP67.csv`（22.3 MB）
- `rdata_metaDataTable_RNAiID_WBID.csv`（0.5 MB）
