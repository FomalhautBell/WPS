# Progressive stacking go/no-go log

## Stage 1

Best fusion candidate: `geo3_knn_mlp_svd_ridge`.
Paired weighted macro ΔAP: 0.002582 (95% CI 0.000864, 0.004307).
Paired pooled ΔAP: 0.010464 (approximate 95% CI 0.002410, 0.013099).
Decision: **GO**. GO: 主指标配对 bootstrap CI 全部高于 0，且 pooled AP 未显著下降。

## Stage 2

Best feature set: `F1`. Paired ΔAP -0.004908 (95% CI -0.007080, -0.002946). Decision: **NO-GO**. NO-GO: 逻辑回归未同时满足主指标显著提高和 pooled AP 不显著下降；按规则跳过 GBM。

## Final

Selected output: `geo3_knn_mlp_svd_ridge`. `final_stack_scores.npy` contains this OOF matrix.
No base learner was retrained in the progressive OOF comparison.

## Strict nested verification

Audit folds 1–2 (199 conditions) were fully excluded. KNN, Ridge and MLP-SVD were retrained on development folds 3–10, including rebuilt OOF predictions within those eight folds. The strictly nested stack selected weights KNN/MLP-SVD/Ridge = 0.8/0.1/0.1.

- Strictly nested weighted macro soft AP: 0.424251
- Non-nested weighted macro soft AP on the same audit rows: 0.429590
- Nested minus non-nested: -0.005339

The absolute difference is below the preregistered 0.01 threshold, so the non-nested OOF result is retained; a full nested rerun of all ten test folds is not required.

## High-reliability replicate ceiling comparison

On the 16 high-reliability repeated targets, the oracle soft AP is 0.382977. Using the expanded KNN/Ridge grids and BCE=1 neural OOF scores, the model/oracle ratios are: Ridge 94.02%, final Geo3 stack 93.53%, MLP-base 92.89%, KNN 92.23%, MLP-SVD 90.02%, GNN-SVD 83.06%, GNN-base 81.64%, and marginal 79.40%. See `high_reliability_oracle_comparison.csv`.

Pooled bootstrap differences use 256 quantile-bin sufficient statistics; point estimates are exact.
