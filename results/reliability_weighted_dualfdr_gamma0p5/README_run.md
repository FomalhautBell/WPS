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
knn_one_sided,0.29748781263287566,0.27140370939785335,0.32380721559996745,0.06689180626070396,0.08219686066785295,0.3443285537089252
ridge,0.28466568459490504,0.2566203287556586,0.30972192090831324,0.04166320365259436,0.059638166733745716,0.33264568597573685
mlp_base,0.277254017041572,0.25319427715581905,0.3015337521985517,0.05673179289391947,0.07469204571180248,0.3218037125449585
mlp_svd_profile,0.27357973766701577,0.24888337388327966,0.2965806862363227,0.05989998348762174,0.07524219591785779,0.31514665893736865
gnn_base,0.24730942714199647,0.2244815183479662,0.2682094699665083,0.04485688707723446,0.05419100802910384,0.2872837281766284
gnn_svd_profile,0.2695504772951786,0.24566828230174348,0.2934922402903851,0.047802489059729295,0.06799647541293247,0.312254902408521
marginal,0.24750615772999773,0.22447060949694003,0.26979880703171555,0.02961667522030723,0.04138345799599122,0.2880911578819847


Low-stratum oracle is marked 不可评估 by design.
