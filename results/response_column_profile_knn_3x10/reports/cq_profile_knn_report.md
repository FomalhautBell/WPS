# 严格训练折 response-column-profile KNN

- 对测试 RNAi 基因 q，c_q 只使用该 outer fold 的训练行 k：`c_q[k]=1[Y[k,q] != 0]`。
- q 的测试响应行 `Y[q,:]` 从不作为 c_q 输入；每折 `context_test_row_overlap=0`。
- 对候选训练基因 X，c_X 使用完全相同的训练行 k；候选行也不与测试行重叠。
- 预测为 c_q cosine 最近训练 X 的真实训练响应行的 inverse-distance 加权平均。
- c_q 需要 q 本身有 readout 列，因此只在此子集上比较；GO-KNN 已按该同一子集和其原外层折选定超参数重算。

详见 `summary_metrics.csv`、`fold_context_audit.csv` 与 `hyperparam_search_log.csv`。
