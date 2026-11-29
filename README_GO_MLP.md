# GO-MLP：Worm Perturb-Seq Wald 矩阵训练

运行环境为用户指定的 ESMENV：

```bash
/root/miniconda3/envs/ESMENV/bin/python train_go_mlp_wald.py --repeats 20
```

脚本仅使用稠密 `z_post_publication_normalized_wald_mat_full_matrix.WBID.csv`；不会读取稀疏余弦图。WPS 原始文件是“读出基因 × RNAi”，训练时转置为“RNAi × 读出基因”。每个外层 CV fold 都只以训练 RNAi 行拟合 WPS 截断 SVD、Ridge、KNN 索引和 MLP。NTP 参数和 GO embedding 都来自外部数据，因此可以在所有 fold 间共用。

默认设置为 20 次重复的 RNAi 基因 10-fold CV，外部 GO embedding 及 WPS 各 64 个截断 SVD 分量（可用参数调整）。MLP 是：

```text
GO embedding -> Linear(d_in, 128) -> LayerNorm -> GELU -> Dropout -> Linear(128, r)
```

训练损失是在重构 Wald 空间中、按 NTP 收缩噪声标准化的 Huber loss。为兼顾 20×10 CV 的 GPU 效率，每个更新随机抽取 2,048 个读出基因；这仍是该损失的无偏随机估计。早停验证集从该 fold 的训练 RNAi 中划出，不使用测试 RNAi。

结果写入 `results/go_mlp_wald_dense/`：

- `summary_metrics.csv`：以 fold 为单位的均值、标准差、标准误与 95% CI；
- `summary_metrics_micro.csv`：全部 test-RNAi 行的微平均；
- `fold_metrics.csv`、`per_rnai_metrics.csv`：逐 fold 和逐 RNAi 指标；
- `ntp_noise_parameters.csv`：67 个 NTP 得到的每读出基因零中心与噪声；
- `external_annotation_embedding_metadata.json`：各注释源的 IC、过滤和嵌入审计信息；
- `run_config.json`：完整可复现配置。

可以中断后以同一输出目录追加 `--resume`；完整的 `(repeat, fold)` 已写入时会跳过，不会覆盖已有结果。

若需要固定训练 100 个 epoch、每 10 个 epoch 记录一次 GO-MLP 的泛化趋势，可运行：

```bash
/root/miniconda3/envs/ESMENV/bin/python train_go_mlp_wald.py \
  --output-dir results/go_mlp_wald_dense_epoch100_trend10 \
  --repeats 20 --max-epochs 100 --trend-every 10 --disable-early-stopping
```

每一检查点的 fold 指标写入 `mlp_epoch_trends.csv`，跨 200 个 fold 的均值和 95% CI 写入 `summary_mlp_epoch_trends.csv`。这些是 held-out RNAi 的只读报告快照，绝不回传给优化器、早停或任何超参数选择。

长训练可放入 `tmux`。例如，固定训练 1,000 epoch、每 50 epoch 记录指标、每 100 epoch 保留可恢复模型权重：

```bash
tmux new-session -d -s go_mlp_1000 \
  'cd /root/WPS && /root/miniconda3/envs/ESMENV/bin/python train_go_mlp_wald.py \
    --output-dir results/go_mlp_wald_dense_epoch1000_trend50 \
    --repeats 20 --max-epochs 1000 --trend-every 50 --checkpoint-every 100 \
    --live-trend-output --disable-early-stopping \
    > results/go_mlp_wald_dense_epoch1000_trend50/training.log 2>&1'
```

每个 fold 的 `fold_context.pt` 仅保存一次 SVD 解码矩阵与数据索引；十个 `epoch_XXXX.pt` 文件仅保存 MLP 参数。因此它们共同构成可恢复的 epoch 100、200、…、1,000 检查点，而不会重复写入大型 SVD 矩阵。
