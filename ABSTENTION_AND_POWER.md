# 两个后续实验：功效归一化、弃权曲线、全身组织表达

> 承接 STRENGTH_PREDICTION.md。三件事都做了：功效归一化不改观、弃权曲线有效但被 oracle 上界包住、全身组织表达对 gate 无益。
>
> **2026-11-30 更正**：第 3 节的"组织表达无益"是**阶段错配**下的结果，不能当作结论。核实后确认 WPS 测的是 **gravid adult（妊娠成虫）**，
> 而我们用的 Cao 2017 是 **L2 幼虫**、CeNGEN 是 **L4 幼虫且只有神经元**。证据见第 3 节末尾的"阶段核实"。

## 1. 功效归一化：换目标没有帮助

n_calls 是检测功效（能被检出多少），不是效应量本身。PerturbPlan 的思路是把它拆成「效应量 × 表达 × 样本数 × 试剂效率」。
最直接的检验：把目标从 n_calls 换成检出率（除以该构建体的可检出基因数 n_tested）。

| 目标 | OOF Spearman |
|---|---|
| log1p(n_calls)（现状） | **0.4747 ± 0.123** |
| log1p(n_calls / n_tested) | 0.4750 ± 0.120 |
| log-odds 检出率 | 0.4279 ± 0.137 |

没有任何改善。一个直接原因：n_tested 在构建体间差异不大（中位 6,664，范围 6,198–8,195），它和 n_calls 的相关只有 +0.306，归一化后双构建体的可复现性也没变（0.775 → 0.771）。

也就是说：在这份数据里，「可检出基因数」这个功效因子几乎是常数，n_calls 本身已经近似等于检出率。功效拆解在这里给不出新信息——它解释的是为什么不同构建体之间差异不大，而不是构建体之间的差异从哪来。

## 2. 弃权曲线：gate 有效，disagreement 无效

按 314 个 WBID（≥10 个调用）评估，模型是 GO-kNN 与 text-kNN 的平均。

### 按 gate 分数排序（高 = 自信）

| 覆盖率 | n | AP（模型） | AP（marginal） |
|---|---|---|---|
| 100% | 314 | 0.2545 | 0.1936 |
| 80% | 251 | 0.2823 | 0.2078 |
| 60% | 188 | **0.3149** | 0.2350 |
| 40% | 125 | **0.3861** | 0.2803 |
| 20% | 62 | **0.4962** | 0.3386 |
| 被弃权的那部分 | 252 | 0.1950 | — |

覆盖率降到 20% 时 AP 从 0.25 升到 0.50，被弃权集合的 AP 只有 0.195。这是「只报有把握的扰动」的定量版本。

### 对照：按双模型分歧排序（arXiv 2610.18880 的 AD 信号类比）

| 覆盖率 | AP |
|---|---|
| 100% | 0.2545 |
| 60% | 0.2542 |
| 20% | 0.2343 |
| 被弃权的那部分 | **0.2594（比留下的还好）** |

分歧信号完全无效——被弃权的构建体反而更容易。原因可能是：两个 kNN 共享同一批邻居结构，它们的分歧主要反映「最近邻相似度低」，而低相似度的构建体恰好是稀疏/难判的，AP 的方差大但期望不低。

### 上界对照（注意：这条用了测试标签，只能当上界看）

按该构建体自身的 marginal AP 排序（即「挑那些先验本来就很准的构建体」）：

| 覆盖率 | AP |
|---|---|
| 60% | 0.3775 |
| 40% | 0.4599 |
| 20% | 0.5198 |

gate 在 20% 覆盖率上拿到 0.4962，是这个上界的 95%。换句话说：gate 几乎完整地找出了「先验本来就准」的那批构建体——不是因为它懂生物学，而是因为它认得「有响应的扰动先验更准」。
## 3. 全身组织表达：对 gate 没有帮助

数据：Cao et al. 2017（Science）全虫单细胞图谱，从 ZJU 镜像取 dge.txt.gz（31 MB）+ annotation.txt，30,515 个细胞、**28 种细胞类型**（体壁肌 10,508、生殖腺 5,144、缝细胞 3,523、腔胞 1,358、非缝皮下 1,268、胆碱能神经元 1,015…），按细胞类型汇总为 CPM→log1p，得到 **20,271 个基因 × 28 个组织** 的矩阵（data/cao_tissue_expression.csv）。

这是**幼虫 L2 期**（Cao 2017 的取样阶段），而 PLOS Genetics 那篇成人组织文章只给了按组织的基因**排序表**
（s016，且只覆盖转录因子/分泌蛋白/核受体/跨膜蛋白等类别），拿不到全基因矩阵。

### 阶段核实：WPS 其实是成虫

两条独立证据：

1. **本地元数据**（Rdata 的 `metaDataTable`，3,708 条样本）的 `RNAi_seeding_stage` 列：
   L1 = 3,384、L2 = 267、L3 = 51、L4 = 6。**RNAi 从 L1 开始喂**——这是"看起来像幼虫实验"的原因。
2. **论文方法**（Nat Commun 16:4785, 2025）：
   "Animals develop from L1 to **gravid adults** in ~58 hours at 20°C … the **gravid adult transcriptome** was
   most stable between **60 and 68 hours** post-L1-plating. Therefore, we used a time of **~63 hours post-plating**,
   which is in between the first egg laid at 58 hours and the first egg hatched at 68 hours."

即：**接种在 L1，收获在 ~63 h 的妊娠成虫**，测的是成虫转录组。所以：

| 图谱 | 阶段 | 与本数据匹配吗 |
|---|---|---|
| Cao 2017（本文用的 28 组织） | L2 幼虫 | ❌ 阶段错配 |
| CeNGEN（41 维神经谱） | L4 幼虫，只有神经元 | ❌ 阶段 + 组织双重错配 |
| PLOS Genet 2018 成年分选组织 | **day-1 成虫**（肠/皮下/肌肉/神经元） | ✅ 阶段匹配，但只有 **PRJNA400796 的 SRA 原始 reads**，GEO 无处理后矩阵 |

因此**第 3 节的负结果只对"幼虫图谱"成立**，不能推出"组织表达对 gate 无用"。要回答原本的问题
（代谢基因在肠/皮下/肌肉起作用），必须用成人组织数据，最现实的做法是从 PRJNA400796 自行定量。

把它（28 维丰度 + 28 维占比，共 56 维）加进 gate：

| gate 特征 | AUC（10 折均值） |
|---|---|
| GO + 表达（logistic，现状） | **0.7936 ± 0.065** |
| + 组织 28（logistic） | 0.7875 ± 0.067（−0.006） |
| + 组织 28（HistGBM） | 0.7743 ± 0.081（−0.019） |

**没有帮助，而且 GBM 更差。** 与之前 CeNGEN 的 41 维神经组织谱（−0.002）方向一致。

可能的原因：
1. **读出是全虫 bulk**，组织特异的调控会被平均掉；扰动基因「在哪表达」与「敲掉后有多少基因动」之间没有直接对应。
2. 组织表达和**基线表达**高度相关，而基线表达已经在模型里。
3. L2 与成虫阶段的组织组成不同（体壁肌/生殖腺占比差异大）。

## 4. 合起来看

| 尝试 | 结果 |
|---|---|
| 功效归一化目标 | 无改善（0.4750 vs 0.4747） |
| 弃权（gate） | **有效**：20% 覆盖率 AP 0.50，达 oracle 上界的 95% |
| 弃权（模型分歧） | 无效 |
| 全身组织表达（28 组织） | gate AUC −0.006 / −0.019 |

**唯一有实用价值的是弃权。** 它不提高模型的预测能力，但让「我们只在有把握的扰动上报数」有了量化依据：报 20% 的扰动，AP 0.50；报 60%，0.31；全报，0.25。

## 5. 复现

~~~bash
python eval_abstain.py          # 弃权曲线（gate / disagreement / oracle 三列）
python eval_power.py            # 功效归一化的目标对照
python eval_gate_tissue.py      # 组织表达进 gate
~~~

数据：data/cao_tissue_expression.csv（20,271 × 28）、data/cao_tissue_expression_970.csv（扰动基因子集）。
原始下载：https://bis.zju.edu.cn/cellatlas/data/caenorhabditis-elegans-cell-atlas/Caenorhabditis_elegans_dge.txt.gz

## 6. 补做：阶段匹配的成人组织（Roux et al. 2023）

第 3 节用的是幼虫图谱（Cao 2017 = L2、CeNGEN = L4），阶段不匹配。按 WPS 论文自己 Fig. 5b 用的
Roux et al. 2023（Cell Reports 42:112902）成虫单细胞图谱重做了一次。

阶段核实：本地元数据 RNAi_seeding_stage 为 L1 3384 / L2 267 / L3 51 / L4 6（RNAi 从 L1 开始喂）；
论文方法写明 L1 到 gravid adult 约 58 h，gravid adult 转录组在 60-68 h 最稳定，实际约 63 h 收获；
参考 TPM 谱也来自 62-65 h 的 vector control。所以 WPS 测的是妊娠成虫。

数据获取：Roux 的 per-cell 聚类标签没有随论文或 GEO 发布（GSE208154 只有每样本 barcodes/features/matrix；
Cell Reports 正文 403；Europe PMC 5xx；Calico 门户无数据端点）。因此用作者自己的 Table S2 标记基因
加 Table S1 的 cluster 到组织映射给细胞打分归类。

流程：day-1 样本 GSM6338211（11,000 nuclei）+ GSM6338216（11,604 nuclei）；每个 cluster 取 20 个标记基因
的 log1p CPM 均值，减基因均值后按列 z 标准化；细胞取 argmax（211 个 cluster），再经 Table S1 映射到
"Tissue type (higher degree)"；伪 bulk 为原始 counts 求和后 CPM 再 log1p。

限定四个代谢组织后：neuron 8,105 / muscle 1,583 / hypodermis 1,311 / intestine 605（单个样本）。
标记验证：myo-3 到 muscle、unc-119 到 neuron、ges-1 / vit-2 / elt-2 到 intestine 均正确；
dpy-7 被分到 intestine（应为 hypodermis），说明注释仍有误差。

结果：

| gate 特征 | AUC |
|---|---|
| GO + 表达（logistic） | 0.7936 |
| + 成人四组织（logistic） | 0.7936（-0.0001） |
| + 成人四组织（HistGBM） | 0.7756（-0.0180） |

换成阶段匹配的成人图谱后结论不变：组织表达对"会不会响应"没有增益。
三次独立尝试方向一致（CeNGEN L4 神经 41 维 -0.002、Cao L2 全身 28 维 -0.006/-0.019、Roux day-1 成人 4 维 -0.0001/-0.018）。

仍存的不确定性：本表注释由标记基因推断，不是原文聚类（dpy-7 已示误差），且神经元占 75%（图谱本身偏神经）。

数据：data/roux_day1_four_tissue.csv（30,166 x 4）、data/roux_day1_four_tissue_970.csv（扰动基因子集）。
## 7. 组织谱能否给出更好的表达量估计（否）

假设：即使"在哪表达"不直接决定"多少基因动"，组织谱也可以让 GBM 学出一个更稳健的表达量，
而表达量与 n_calls 相关（rho=+0.43），所以间接有益。直接检验：

| n_calls 与 ... 的 Spearman | rho |
|---|---|
| WPS 对照 log1p CPM（现状） | **+0.426** |
| Roux 四组织求和 | +0.281 |
| Roux 最大组织 | +0.273 |
| Roux 各组织均值 | +0.286 |
| WPS 与 Roux 求和之间 | +0.615 |

| gate 用的表达量 | AUC |
|---|---|
| **WPS 对照** | **0.7936** |
| Roux 组织求和 | 0.7616 |
| 两者都给 | 0.7926 |

组织谱推出的表达量**更差**，合用也没有增益。原因清楚：WPS 对照与响应同平台、同阶段、同流程；
Roux 是 snRNA 对 bulk、day-1 对 gravid adult，且细胞类型是标记基因推的。跨平台加近似注释，
多出来的全是噪声。

**结论**：表达量与 n_calls 确实相关，但现有的 WPS 对照测量已经是最优表达估计；换数据源只会降级。
要在这个环节改进，方向是**降噪**（稳健均值、按 library 匹配对照），不是换图谱——这一条还没试。

## 8. 共表达核：论文说"响应相似跟随共表达"，我们验了

WPS 论文 Fig. 5g 的结论是：扰动-扰动响应相似性与 **NHR 共表达**显著相关，而与蛋白相似性无关。
他们用的是 Walhout 组的 C. elegans 表达汇编（4,796 samples / 177 datasets，来自 374 个 WormBase 数据集）。

**汇编本身拿不到**：WormFlux 站点在（wormflux.umassmed.edu），但 WormClust 页面 404；汇编由实验室自己从
WormBase 原始数据构建，没有以单个矩阵发布。

**替代**：GeneMANIA 的 C. elegans 共表达网络集合——37 个独立研究的 `Gene_A / Gene_B / Weight` 文件，
我们拿到 22 个（173 MB），合并成 970 x 970 的加权邻接。覆盖率 96.6%（937/970 个扰动基因至少有 1 个伙伴），
度中位数 48。

结果（kNN k=63、gamma=3、library-out、314 个 WBID）：

| 核 | AP | Δ vs marginal |
|---|---|---|
| GO | 0.2460 | +0.0523 |
| text | 0.2550 | +0.0614 |
| **coexpr** | 0.2301 | **+0.0365** |
| **text + coexpr** | **0.2627** | **+0.0691** |
| go + coexpr | 0.2569 | +0.0633 |

三点：

1. **共表达本身有效但弱于文本嵌入**（+0.0365 vs +0.0614），远好于蛋白嵌入（ESM 为净负）。
   这与论文"响应跟随共表达、不跟随蛋白相似性"一致。
2. **它是互补的**：text+coexpr 比 text 高 +0.0077，go+coexpr 比 GO 高 +0.0110。
3. 目前只用了 22 个网络、单次重复、固定超参，还**没做打乱对照**（共表达结构是基因级的，需要用打乱标签的核做对照）。

数据：`migration/PIE/genemania/`（22 个权重文件）、`coexpr_kernel.npy`。脚本：`coexpr_build.py`、`coexpr_knn.py`。

## 9. 共表达三条路线：WPS 自身、GeneMANIA、重建汇编

论文 Fig. 6g 的结论是"扰动-扰动响应相似性跟随 NHR 共表达"。我们把它拆成三种可得的数据源分别检验。

### 9.1 WPS 自身当汇编（762/970 个扰动基因同时是读出基因）

做法：对训练构建体，取两个基因作为读出列的二元调用向量，算 Pearson（等于共调用相关）；
按 library-out 折，只用训练构建体计算，测试库整列排除。

| 核 | AP | Δ vs marginal |
|---|---|---|
| GO | 0.2460 | +0.0523 |
| text | 0.2550 | +0.0614 |
| **WPS 自身共调控** | 0.2060 | **+0.0124** |
| text + WPS 自身 | 0.2472 | +0.0535 |

**很弱，而且拼进 text 反而更差**（0.0535 < 0.0614）。原因：只有约 900 个训练构建体、标签是稀疏二元调用，
两列的相关估计噪声很大；而且相关主要由"两个基因都很常被调用"驱动（prevalence），这部分 marginal 已经有了。

### 9.2 重建 Walhout 汇编（SPELL 公开数据）

确认了汇编是公开数据拼的：`WalhoutLab/WormClust` 仓库的 `CombineWormData.sh` 写明
`wget ftp://caltech.wormbase.org/pub/wormbase/spell_download/datasets/WB*csv`，约 400 个数据集，
过滤（≥10 条件、≥100 基因）→ 每个数据集 z 标准化 → 合并。

SPELL 数据集目录现在仍可访问（`caltech.wormbase.org/pub/wormbase/spell_download/datasets/`，466 个 CSV）。
我们全部下载（466 个，455 秒），按同样规则过滤后 **209 个数据集**可用，得到 970 x 970 的共表达矩阵
（每对基因取各数据集 Pearson 的均值；论文用的是中位数，这一版先用均值）。

| 核 | AP | Δ vs marginal |
|---|---|---|
| GO | 0.2460 | +0.0523 |
| text | 0.2550 | +0.0614 |
| **重建汇编共表达** | 0.2243 | **+0.0307** |
| text + 汇编 | 0.2531 | +0.0595 |
| go + 汇编 | 0.2523 | +0.0587 |

### 9.3 GeneMANIA 共表达网络（22 个研究）

| 核 | AP | Δ vs marginal |
|---|---|---|
| **GeneMANIA 共表达** | 0.2301 | **+0.0365** |
| text + GeneMANIA | **0.2627** | **+0.0691** |

### 9.4 三种来源的结论

| 共表达来源 | 单独 ΔAP | 叠在 text 上的增量 |
|---|---|---|
| GeneMANIA（22 网络） | +0.0365 | **+0.0077** |
| 重建汇编（209 数据集，均值） | +0.0307 | −0.0019 |
| WPS 自身共调控 | +0.0124 | −0.0079 |
| （对照）ESM 蛋白嵌入 | 负 | 负 |

**共表达方向全部为正，且远好于蛋白相似性——与论文结论一致；但没有任何一种超过文本嵌入（+0.0614），
也只有 GeneMANIA 那版有轻微正增量。**

待改进：汇编版按论文用**中位数**（而非均值）聚合，会抑制小数据集的极端相关；
以及 22 个 GeneMANIA 网络只下了一半，补齐可能有变化。

脚本：`build_coexpr_kernel.py`、`build_compendium.py`、`eval_coexpr_kernel.py`、`eval_compendium_kernel.py`、
`spell_download.py`。矩阵：`compendium_coexpr.npy`（970 x 970）。
