# WPS 评估复核 v2

本次本地重跑以 `d35a929` 为起点。保留原始结果目录，以下数值来自修正后的分折与评分代码。两项任务使用不同目标与样本筛选条件，分别解读。

## 哪些读出基因会被调用为 DE

按原始 WBID 分组，每轮在组级重新打乱，种子为 20261129、20261130、20261201。三轮各 10 折，测试划分互不相同。训练和测试没有重复 WBID。主分析取 dualFDR < 0.05、调用数 ≥10 的 331 个留出构建体，共 314 个 WBID。先对同一构建体的预测指标跨轮取均值，再按 WBID 平均。表中区间按 WBID 配对重采样 2,000 次，反映给定折外预测下的抽样波动。

| 方法 | AP | 相对 marginal 的 ΔAP [95% CI] | 打乱特征后 ΔAP |
|---|---:|---:|---:|
| marginal | 0.1990 | — | — |
| GO-kNN | 0.2544 | +0.0554 [0.0403, 0.0705] | −0.0553 |
| GO Ridge | 0.2559 | +0.0569 [0.0437, 0.0708] | −0.0385 |
| 文本核 | 0.2732 | +0.0742 [0.0591, 0.0897] | −0.0108 |
| 文本核 + WormPath | 0.2829 | +0.0839 [0.0680, 0.1000] | −0.0101 |

**WormPath 相对文本核的配对 ΔAP 为 +0.0097 [0.0034, 0.0171]。** 同一对比在打乱特征后为 +0.0006，相减约 +0.0091。区间针对真实特征的配对差。一次打乱仅提供诊断，无法估计完整的置换零分布。

文本与层级核在每个外折的训练集内部做 5 折 WBID 分组选择，共评估 84 个配置。WormPath 的 h=0.5、ρ=0.5、γ=3 在 24/30 个外折入选。GO 注释词表、文本标准化及 PCA 仍利用全部扰动的无标签特征。结果适用于候选基因特征预先可见的场景。复用了已探索的数据与网格，未做独立外部验证或多重比较校正。

[主评估](eval_protocol_dualfdr/summary_main.csv) · [主评估打乱对照](eval_protocol_dualfdr/summary_shuffle_control.csv) · [外折清单](eval_protocol_dualfdr/folds_main.csv) · [层级核](eval_tree_dualfdr/summary.csv) · [配置选择](eval_tree_dualfdr/selected_configs.csv) · [层级核打乱对照](eval_tree_dualfdr_shuffle/summary.csv)

## 44 个转录程序的预测

目标为各程序内截断至 ±10 的 Wald z 均值。表中为 published 目标、同时留出基因与文库的 10 折结果。每个构建体先对 44 维向量求 Pearson r，再按 WBID 平均。各子集仅改变评分人群，训练集保留所有合格的训练构建体。响应组按真实调用数 ≥21 事后划定。

| 人群 | WBID | GO-kNN | GO + 通量邻居 | GO + 共享代谢物邻居 | 通量组合减共享代谢物组合 [95% CI] |
|---|---:|---:|---:|---:|---:|
| 全体 | 970 | 0.2066 | 0.2220 | 0.2291 | −0.0071 [−0.0200, 0.0053] |
| 响应组 | 271 | 0.4820 | 0.4990 | 0.4942 | +0.0047 [−0.0163, 0.0261] |
| 代谢组 | 848 | 0.2184 | 0.2337 | 0.2421 | −0.0084 [−0.0222, 0.0052] |
| 代谢且响应 | 233 | 0.4918 | 0.5084 | 0.5064 | +0.0020 [−0.0209, 0.0249] |

通量组合在响应组相对单独 GO 提高 +0.0170 [0.0023, 0.0327]。相对共享代谢物组合的差值区间跨零，现有数据不足以确认通量特有的增益。published 程序定义用到了包含测试扰动的数据。每个训练折独立聚类的 fold_programs 敏感性分析中，响应组相对 GO 为 +0.0108 [−0.0047, 0.0270]。分组泛化需另看 plate 与 pathway 结果。

[基础模型](eval_programs_dualfdr/summary.csv) · [通量特征](eval_programs_flux_dualfdr/summary.csv) · [组合比较](eval_programs_combo_dualfdr/summary.csv) · [构建体与分折](eval_programs_dualfdr/folds.csv) · [按程序相关](eval_programs_dualfdr/program_rho.csv) · [成对相似度](eval_programs_flux_dualfdr/pair_similarity.csv)

## 修订与复现

- 历史 DE 协议在调用默认 GroupKFold 前只打乱了行，三轮使用同一分区。当前内外层均打乱 WBID，内层 AP 按相同分数合并，邻居同分按原始列序。跨脚本配对验证每行的轮次、折号、列号、WBID、阳性数及 marginal AP。工作线程直接共享输入，避免依赖操作系统的 fork 行为。
- 三份程序评估共用构建体映射与分折逻辑。通路计数并列时按名称排序。标准化前剔除训练折内的常数特征。各折的聚类标签摘要存入配置文件。program_rho 先在每个测试折内逐列计算 Spearman，再对程序和折等权平均，常数列记 0。
- covered 要求同一 WBID 在所有测试折均有训练伙伴。成对相似度区间通过重采样 WBID 并按两端出现次数的乘积加权得到。组件间的依赖仍可能存在。背景与构建体元数据的缺失处理见 [数据说明](../../data/README.md)。
- 同步更新了其他使用该分折逻辑的评估入口。这里只重跑下列命令涉及的实验，其他目录中的历史结果没有重新估计。

本次环境为 Python 3.12.9、NumPy 2.5.5、SciPy 1.18.1、pandas 3.1.1、scikit-learn 1.9.1、xlrd 2.0.2。建议在单独的工作副本中从仓库根运行。下列命令将重新生成对应的 v2 结果和活动表。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python build_program_activity.py
python eval_protocol.py --overwrite
python eval_protocol.py --shuffle-control --overwrite
python eval_tree.py --workers 4 --overwrite
python eval_tree.py --workers 3 --shuffle-control --overwrite
python eval_programs.py --overwrite
python eval_programs_flux.py --overwrite
python eval_programs_combo.py --overwrite
python -m unittest discover -s tests -v
```

只核验已提交的表和分折时，执行最后一条即可。
