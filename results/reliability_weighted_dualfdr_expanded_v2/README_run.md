# Reliability-weighted dualFDR DE prediction

主标签：`Y=clip((1-dualFDR-0.5)/0.5,0,1)`；NA→Y=0。
新标签下的 AP 绝对值与 lfdr 时代的 0.11/0.14 不可比；实测 soft random 线从 0.046 降到 0.0209。只比较模型/oracle 比值和模型间配对差。

## Commands

```bash
python evaluate_reliability_weighted_soft_lfdr.py --legacy_check --label_source lfdr_cache
python evaluate_reliability_weighted_soft_lfdr.py --run --output-dir results/reliability_weighted_dualfdr_expanded_v2
python evaluate_reliability_weighted_soft_lfdr.py --run --gamma 0.5 --output-dir results/reliability_weighted_dualfdr_gamma0p5
python evaluate_reliability_weighted_soft_lfdr.py --run --self_rule on --output-dir results/reliability_weighted_dualfdr_self_on
python evaluate_reliability_weighted_soft_lfdr.py --run --zero_floor --output-dir results/reliability_weighted_dualfdr_zero_floor
python evaluate_reliability_weighted_soft_lfdr.py --run --lambda_bce 0.1 --output-dir results/reliability_weighted_dualfdr_bce0p1
```

## Key metrics

model,macro_soft_ap_lambda_weighted,macro_soft_ap_lambda_weighted_ci_low,macro_soft_ap_lambda_weighted_ci_high,macro_soft_ap_low,macro_soft_ap_mid,macro_soft_ap_high
knn_one_sided,0.39763511320679923,0.36905579541183503,0.42561789779658266,0.06720464315286023,0.08167969488903823,0.34390592684085397
ridge,0.38524494591097225,0.35330978322107665,0.41256204441180155,0.03648609246347042,0.0539533862882492,0.32749661211015724
mlp_base,0.38213350020271264,0.3552276721670362,0.40814667517046666,0.05184242432323897,0.06361418550642157,0.3291330209133269
mlp_svd_profile,0.38044612043872117,0.35182109654269317,0.4049503780743836,0.04399035945813851,0.06684090549006136,0.3262367760511459
gnn_base,0.3436736402644034,0.31616540677606086,0.3678488151183759,0.039629590121399605,0.04928695308753429,0.2917973701572326
gnn_svd_profile,0.3719350284726999,0.3438319690497766,0.39884460422474255,0.044382306473468254,0.058189385626310236,0.31749224353432864
marginal,0.3420752873112102,0.3155923440232336,0.36671162751048,0.023885772347281294,0.03603099721750627,0.28388370749811387


Low-stratum oracle is marked 不可评估 by design.
