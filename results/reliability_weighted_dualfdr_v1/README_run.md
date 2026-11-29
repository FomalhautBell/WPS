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
knn_one_sided,0.3980086828430448,0.36961044746361493,0.4258844771686482,0.06724348594709949,0.08198023970538645,0.3443945184900368
ridge,0.38524494591097225,0.35330978322107665,0.41256204441180155,0.03648609246347042,0.0539533862882492,0.32749661211015724
mlp_base,0.3762690657672581,0.3488219659445685,0.4013787583955638,0.05372990024112008,0.06954774458542269,0.32572226265562443
mlp_svd_profile,0.37676708947632276,0.3489856166817477,0.4002831489830017,0.05269677056898931,0.07122947280459414,0.32446533731038707
gnn_base,0.3429361215602186,0.31617586921049984,0.3666566964142732,0.04223616829943167,0.05176390462837632,0.2919403680163964
gnn_svd_profile,0.37154462698387913,0.3445595418263519,0.3982057699046537,0.044241333615049866,0.06253756737851311,0.31830356176234914
marginal,0.3420752873112102,0.3155923440232336,0.36671162751048,0.023885772347281294,0.03603099721750627,0.28388370749811387


Low-stratum oracle is marked 不可评估 by design.
