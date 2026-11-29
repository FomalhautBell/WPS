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
