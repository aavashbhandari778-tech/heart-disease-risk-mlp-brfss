# Results

Table 1. Test-set results (n = 61,755; 4,994 positive), notebook 01, cell 24.

| Model | Threshold | Accuracy | Balanced acc. | Precision | Recall | Specificity | F1 | MCC | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| MLP (tuned threshold) | 0.714 | 0.8634 | 0.6979 | 0.2961 | 0.5004 | 0.8953 | 0.3720 | 0.3141 | 0.8393 | 0.3152 |
| MLP (threshold 0.50) | 0.500 | 0.7057 | 0.7661 | 0.1942 | 0.8382 | 0.6940 | 0.3154 | 0.3044 | 0.8393 | 0.3152 |
| Logistic regression | 0.712 | 0.8603 | 0.6989 | 0.2910 | 0.5064 | 0.8914 | 0.3696 | 0.3119 | 0.8381 | 0.3126 |
| Majority class | 0.500 | 0.9191 | 0.5000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0809 |

Table 2. Notebook 02 (processed features), test set, cell 25.

| Model | Threshold | Accuracy | Balanced acc. | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| MLP, 32 units | 0.714 | 0.8601 | 0.7036 | 0.2931 | 0.5168 | 0.3741 | 0.8400 | 0.3170 |

Re-run of notebook 01 on 11 December 2026 (full output in `rerun_2026-12-11.txt`): ROC-AUC 0.8388, PR-AUC 0.3149, recall 0.4868, precision 0.3018 (threshold 0.703; optimiser search selected SGD with momentum). Threshold-free metrics matched the saved run within 0.001; threshold-dependent metrics shifted with the new threshold.

Bootstrap 95 % confidence intervals for the tuned MLP (saved run, notebook 01, cell 26): ROC-AUC 0.839 [0.835, 0.844], PR-AUC 0.315 [0.304, 0.328], recall 0.500 [0.487, 0.512], precision 0.296 [0.286, 0.306].
