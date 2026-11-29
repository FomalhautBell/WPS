# PIE on Worm Perturb-Seq — 状态与阻塞点

这里放的是把 WPS 接到 [Arc 的 PIE](https://github.com/ArcInstitute/pie) 上做零样本推理的准备工作。
**推理本身还没跑通**，原因见下面「阻塞点」，代码和方法已经就绪，欢迎接着往下推。

## 已完成

| 组件 | 脚本 | 产物 |
|---|---|---|
| 对照表达均值 | `build_worm_controls.py` | `ctrl_means.npz`（39,575 个基因的 log1p(CPM) 均值，来自 427 个空载对照） |
| preprocessed 目录 | `build_worm_preprocessed.py` | `worm_preprocessed/`（9491 个读出基因、1 个 context `celegans`、controls-only） |
| 知识源 | `build_worm_sources.py` | `sources/{gene_text,perturbation_text,context_text}/`（OpenAI text-embedding-3-large，3072 维） |
| 查询表 | `make_query.py` | `query.json` = `{"worm.celegans": [970 个扰动基因]}` |

checkpoint 用 `arcinstitute/PIE_replogle_xdataset` 的 `best_auprc.ckpt`（922 MB）。

## 阻塞点：官方 `pie infer` 强依赖训练侧数据

`pie.predict.predict_loaded()` 里：

```python
dm = PieDataModule(data_cfg, None, loaded.stats, seed=..., evidence_source=train_data)
dm.setup_stats(rank=0)          # 有 pinned stats 时直接返回
refs = dm.rows_from_query(...)  # 我们的查询行
dataset = dm.make_dataset(refs, "none")
#   → self._ensure_evidence(forbidden)
#      → load_or_build_evidence(训练目录, 训练 split, ..., fdr_threshold, cache_root, ...)
```

而 `load_or_build_evidence()` 的第一行就是：

```python
contrib = contributing_dirs(dirs, resolve_split(train_split, dirs))
if not contrib:
    raise ValueError("no row of any preprocessed dir is listed in the train split")
```

一个 controls-only 目录（`num_rows = 0`）永远凑不出 `contrib`，所以**必须**把至少一个有真实行的训练目录一起传给
`preprocessed_dirs`。而且算出来的 `evidence_key` 之后还要和 checkpoint 里钉死的
`data_stats.evidence_key` **严格相等**，否则 `_ensure_evidence` 直接抛错。

官方文档里那句 *"preprocessed_dirs points at other preprocessed dirs (for example a controls-only dir)"*，
意思是「训练目录 + 你的 controls-only 目录」，不是「只用你自己的目录」。

### 训练数据有多大

| 数据集 | preprocessed 部分 |
|---|---|
| `pie_tahoe100m` | 21.7 GB |
| `pie_x_atlas_orion` | 6.2 GB |
| `pie_replogle_nadig_essential` | 0.8 GB |
| `pie_jiang` + `pie_arc_vcc_25` | ~0.5 GB |
| 合计 | **≈ 30 GB** |

另外还需要 `arcinstitute/PIE_splits`（10.7 MB）里的 `train.json`（`data_stats.train_json_sha256` 也是钉死的）。

## 两条可走的路

**A（忠实）**：下满 30 GB preprocessed + PIE_splits → 官方 `pie infer`，evidence 来自人类训练集。
走 hf-mirror（`https://hf-mirror.com/datasets/arcinstitute/<repo>/resolve/main/...`）不经过代理；
实测约 1 MB/s，30 GB 约 8 小时。

**B（轻量）**：只下 `pie_replogle_nadig_essential`（0.8 GB）当 evidence 供体，worm 目录并列传入。
需要自己算 `evidence_key`（`load_or_build_evidence(replogle_dirs, replogle_train_split, ...)`）并 patch 进
`LoadedCheckpoint.stats`，同时把 `config.data` 的 `preprocessed_dirs / split_dir / source_dirs` 换成本地的。
科学上说得通（PIE 本来就有跨数据集迁移设定），但 evidence 是人类的，需要如实标注。

**C（已完成，见仓库根目录）**：不跑 PIE 架构，直接用 PIE 的同款知识源（`text-embedding-3-large`）
在我们自己的评估协议里做对照。结果见 `EVAL_PROTOCOL.md`「扰动侧第四条路」：
`GO + OpenAI 文本` 的 Ridge 上是 **+0.0659**，配对检验比纯 GO 高 **+0.0061 [+0.0027, +0.0094]**（206/314 个 WBID）。

## 实测记录：缩减版跑完 + 阳性对照（2026-11-29）

按上面 B 路径实际跑了一遍，**结论是这个版本不可用**，记录如下。

### 跑通了什么

| 步骤 | 结果 |
|---|---|
| donor 下载 | jiang 220 MB + arc_vcc_25 49 MB（xet CDN 会间歇断，`--http1.1` 加重试可过） |
| 人类 + 线虫源合并 | `gene_text` 41,175 键 / `perturbation_text` 13,411 键 / `context_text` 89 键 |
| evidence | key `57890028a5d3`，donors 只有 `arc_vcc_25, jiang`（488 个配对） |
| 模型加载 | 8 个源缺失 → `load_state_dict(strict=False)` + 过滤 unexpected keys |
| 推理 | 970 扰动 × 9491 基因，CPU 3.7 s/batch，约 8 分钟 |

### 踩到并绕过的三个坑

1. **`resolve_split` 报 unknown dataset**：原 `train.json` 有 71 个 context、5 个数据集，我们只有 2 个。
   → `mk_worm_split.py` 过滤出 `worm_xdataset/train.json`（24 context / 488 配对），`train_json_sha256` 一并重算。
2. **`mat1 and mat2 shapes cannot be multiplied (16384x6 and 12x64)`**：checkpoint 按 4 个 donor 训练
   （`evidence_prov_enc` 输入 `3 * n_donor = 12`），我们只有 2 个（6 维）。
   → 在 `pie.model.evidence.encoder` 外面包一层零填充，缺的 orion/tahoe 槽位补 0。
   **这一步本身就会影响结果**：证据编码器看到的 12 维里有一半恒为 0。
3. **CPU 上 bf16 是模拟的**，换成 `precision="32-true"`；顺带加 `PieModel.forward` 计数器才有进度可看
   （PIE 的 predict 循环本身不打印任何日志；`py-spy` 在 macOS 要 root，用不了）。

### 线虫结果（看起来很差）

| 指标 | AP | ΔAP vs marginal | 95% CI | 赢的 WBID |
|---|---|---|---|---|
| PIE `p_de` | 0.0403 | −0.1590 | [−0.175, −0.143] | 5% |
| PIE `|lfc|` | 0.0411 | −0.1581 | [−0.175, −0.142] | 9% |
| marginal | 0.1993 | — | — | — |

预测本身没有退化（`p_de` 0.198–0.733，`lfc` −1.46–+2.11，逐行 9466 个不同取值），
但中位 `p_de` = 0.42 表明**在 bulk 线虫数据上严重失去校准**。

### 阳性对照：这个数字不可信

同一套 patch、同一份合并源，只把查询换成 **Replogle**（这个 checkpoint 的主场测试集）：

| | AUPRC |
|---|---|
| PIE（我们的接线）在 Replogle 上 | **0.1245** |
| 随机基线（阳性率） | 0.0932 |
| 论文报告水平 | ~0.4–0.5（该 checkpoint 就是按 `best_auprc` 选的） |

**在自家测试集上只比随机高 0.03**，说明缺的东西不是"锦上添花"，而是决定性的：
evidence 供体少了一半（tahoe 51,144 + orion 12,628 个配对全部缺席，只剩 488 个），
外加 8 个知识源缺失。

### 因此

- 线虫那个 −0.159 **不能用来评价 PIE**，它是"证据缺失 + 跨物种 + 尺度错配"的混合结果。
- 要得到可用的数字，至少需要下载 tahoe + orion 的 preprocessed（约 28 GB），
  再补 esm2 / string_space / depmap（约 200 MB）；若要连 `ncbi_text` 也补，再加 43 GB。
- **可复用判据**：以后任何人要在别的数据上跑 PIE，先跑一次 Replogle 阳性对照；
  **AUPRC < 0.3 就说明接线不对**，不必往目标数据上套。

脚本：`pie_infer_worm.py`（推理 + patch）、`pie_control_replogle.py`（阳性对照）、
`eval_pie.py` / `eval_ctrl.py`（评估）、`merge_sources.py`、`mk_worm_split.py`。
对照素材 `pred_worm.npz`（67 MB）与 `pred_ctrl_replogle.npz` 未入库。
## 跑之前还要注意

- `context_text` 现在是**占位符**（全部基因嵌入的均值向量），因为跑的时候本机到 `api.openai.com` 断了；
  `build_worm_sources.py` 里的 `embed()` 会重新取真正的 context 向量（一次调用）。
- `gene_text` 里 152 个基因没有蛋白序列（`esm/` 的 sqlite 里就没有），用了「WBGene 号 + 说明」的兜底文本。
- `perturbation_text` 里 2 个基因同理用占位向量。
- 模型还有 `esm2 / ncbi_text / string_space / depmap_gene_effect / smiles / l1000_tas / prism_secondary / jump_morphology`
  八个源，checkpoint 的 `state_dict` 里都有对应权重。只给三个文本源的话，
  `predict_loaded()` 里写死的 `load_state_dict(..., strict=True)` 会失败，需要过滤 key 后再加载。

## 复现顺序

```bash
# 0) 环境
pip install arc-pie rdata   # PIE 1.0.1 + 读 Rdata
# 1) 对照表达（需要 migration/WPS/metabolicWPS_read_counts_dataset.Rdata，889 MB，未入库）
python pie/build_worm_controls.py
# 2) preprocessed 目录
python pie/build_worm_preprocessed.py
# 3) 知识源（需要 OPENAI_API_KEY）
python pie/build_worm_sources.py
# 4) 查询表
python pie/make_query.py
```

checkpoint 下载：

```bash
curl -L -o best_auprc.ckpt \
  https://hf-mirror.com/arcinstitute/PIE_replogle_xdataset/resolve/main/best_auprc.ckpt
```

## 为什么值得继续做

`EVAL_PROTOCOL.md` 里已经排掉了 ESM、SAE、协方差池化三条扰动侧路线，只有**文本知识**在 GO 之上有增益。
PIE 恰好就是「文本知识 + 变长知识源 + 跨数据集迁移」的完整实现，如果能跑通，是唯一可能明显超过 +0.066 的现成模型。
