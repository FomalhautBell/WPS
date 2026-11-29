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
mlp_base,0.37656652753945197,0.34916458590848315,0.4016341400191821,0.05378646736907457,0.06977214641206562,0.325986080726536
mlp_svd_profile,0.37676100284797565,0.3489697686414196,0.4002765987516568,0.05265490473452358,0.0711996207608045,0.3244604272681816
gnn_base,0.3429358554178116,0.3161758867020884,0.36665652829195317,0.0422361684535525,0.05176391467911792,0.29193983594522416
gnn_svd_profile,0.37154458444017885,0.34455952333730233,0.3982057512037546,0.044241333343631305,0.062537564613028,0.31830347318404967
marginal,0.3420752873112102,0.3155923440232336,0.36671162751048,0.023885772347281294,0.03603099721750627,0.28388370749811387


Low-stratum oracle is marked 不可评估 by design.
