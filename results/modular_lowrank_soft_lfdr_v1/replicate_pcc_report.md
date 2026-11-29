# Replicate soft-Y vector PCC report

- Vector definition: one vector per experiment column, containing Y for all 9,491 response genes.
- Duplicate-condition groups: 37; replicate columns: 80.
- All within-group pairs: 49; valid PCCs: 44; undefined constant-vector pairs: 5.
- Pairwise PCC mean: 0.1949; median: 0.1682; SD: 0.1862.
- Pairwise PCC range: -0.0087 to 0.6733.
- Quantiles (5/25/50/75/95%): -0.0021, 0.0125, 0.1682, 0.3082, 0.5195.
- Fraction PCC > 0: 75.0%; >= 0.3: 25.0%; >= 0.5: 11.4%.
- Group-mean PCC mean: 0.1870; median: 0.1369 (32 groups with at least one valid pair).

## Highest group-mean PCC

| condition_gene | n_replicates | n_valid_pairs | mean_pcc |
| --- | --- | --- | --- |
| WBGene00001245 | 2 | 1 | 0.6733 |
| WBGene00011128 | 2 | 1 | 0.5129 |
| WBGene00009319 | 2 | 1 | 0.5086 |
| WBGene00006914 | 2 | 1 | 0.4299 |
| WBGene00009739 | 2 | 1 | 0.4234 |

## Lowest group-mean PCC

| condition_gene | n_replicates | n_valid_pairs | mean_pcc |
| --- | --- | --- | --- |
| WBGene00013030 | 2 | 1 | -0.0087 |
| WBGene00000996 | 2 | 1 | -0.0022 |
| WBGene00007517 | 2 | 1 | -0.0016 |
| WBGene00017440 | 2 | 1 | -0.0013 |
| WBGene00006601 | 2 | 1 | -0.0003 |

## Undefined pairs

PCC is undefined when either replicate Y vector is constant (in this dataset, typically all-zero).

| condition_gene | replicate_row_a | replicate_row_b | y_mass_a | y_mass_b |
| --- | --- | --- | --- | --- |
| WBGene00006465 | 299 | 688 | 0.0000 | 0.1307 |
| WBGene00008132 | 702 | 903 | 2.7328 | 0.0000 |
| WBGene00010697 | 207 | 463 | 0.0000 | 144.9870 |
| WBGene00013258 | 905 | 946 | 8.8689 | 0.0000 |
| WBGene00017763 | 355 | 693 | 294.8867 | 0.0000 |
