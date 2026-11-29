# Reliability-weighted dualFDR DE prediction

主标签：`Y=clip((1-dualFDR-0.5)/0.5,0,1)`；NA→Y=0。
新标签下的 AP 绝对值与 lfdr 时代的 0.11/0.14 不可比；实测 soft random 线从 0.046 降到 0.0209。只比较模型/oracle 比值和模型间配对差。

## Commands

```bash
python evaluate_reliability_weighted_soft_lfdr.py --legacy_check --label_source lfdr_cache
python evaluate_reliability_weighted_soft_lfdr.py --run --output-dir results/reliability_weighted_dualfdr_v1
python evaluate_reliability_weighted_soft_lfdr.py --run --gamma 0.5 --output-dir results/reliability_weighted_dualfdr_gamma0p5
python evaluate_reliability_weighted_soft_lfdr.py --run --self_rule on --output-dir results/reliability_weighted_dualfdr_self_on
python evaluate_reliability_weighted_soft_lfdr.py --run --zero_floor --output-dir results/reliability_weighted_dualfdr_zero_floor
python evaluate_reliability_weighted_soft_lfdr.py --run --lambda_bce 1.0 --output-dir results/reliability_weighted_dualfdr_bce1
```

## Key metrics

model,macro_soft_ap_lambda_weighted,macro_soft_ap_lambda_weighted_ci_low,macro_soft_ap_lambda_weighted_ci_high,macro_soft_ap_low,macro_soft_ap_mid,macro_soft_ap_high
knn_one_sided,0.39464306895620266,0.36615068903766196,0.42247483038353323,0.05725323071910357,0.07677323607109154,0.34086208593282463
ridge,0.3821965766135082,0.35036938148755953,0.40950448708192655,0.030601298351700692,0.050877454592945216,0.3243691654278137
mlp_base,0.3748840271409836,0.3472521909382068,0.3998245765103361,0.045194015204620346,0.06603988947647166,0.32397564457326705
mlp_svd_profile,0.3737328672421312,0.345981471645572,0.3971993165149891,0.045122327779640876,0.06659133801542404,0.3213561694527962
gnn_base,0.34009398842559313,0.3134856551628414,0.3636748888141732,0.03471569117791726,0.04853745533465344,0.28897305688601554
gnn_svd_profile,0.36870487210411407,0.3418371549258487,0.39533519788843624,0.03875241929737513,0.05883839742855883,0.3153608856003739
marginal,0.33963709484920335,0.3129668116424186,0.36425005673788746,0.01933030308702692,0.03385089644001482,0.28147925058438267


Low-stratum oracle is marked 不可评估 by design.
