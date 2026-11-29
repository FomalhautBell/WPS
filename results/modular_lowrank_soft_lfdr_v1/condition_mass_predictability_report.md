# Condition mass predictability (OOF)

Target: log1p(sum_q Y_iq); conditions: 1011; mass >= 100 positives: 454 (44.9%).
Hyperparameters were selected by inner-validation log-mass MSE within every outer fold.
The zero-cost control is the row sum of the already-saved one-sided KNN response predictions (including the existing self-gene hotfix).

| model | Spearman | AUROC (mass >= 100) |
| --- | ---: | ---: |
| knn_logmass | 0.3162 | 0.6465 |
| ridge_logmass | 0.3230 | 0.6525 |
| knn_score_sum_control | 0.3211 | 0.6486 |
