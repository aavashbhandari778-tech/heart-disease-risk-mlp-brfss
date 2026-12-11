# Heart Disease Risk Classification from Behavioural Survey Data Using a Multilayer Perceptron

A multilayer perceptron (MLP) classifies self-reported heart disease from health and lifestyle variables in the CDC Behavioral Risk Factor Surveillance System (BRFSS), with model and threshold selection on a validation set and a single evaluation on a held-out test set.

![Python](https://img.shields.io/badge/python-3.13-blue)

## Abstract

This capstone project predicts whether a survey respondent reports heart disease, using a cleaned BRFSS extract of 308,771 respondents after duplicate removal. The positive class is rare (8.09 %), so models were compared on validation precision-recall area under the curve (PR-AUC), class weights were used during training, and the decision threshold was tuned on the validation set. The data was split into 60 % training, 20 % validation and 20 % test, stratified by the target. Ten optimiser and learning-rate settings were compared for an MLP with two hidden layers (64 and 32 units, dropout 0.2). On the test set the selected model reached a receiver operating characteristic area under the curve (ROC-AUC) of 0.8393 and a PR-AUC of 0.3152, against a no-skill PR-AUC of 0.0809. At the tuned threshold of 0.714, recall was 0.5004 and precision 0.2961. A logistic regression baseline performed almost identically (ROC-AUC 0.8381), which suggests that most of the signal is close to linear in these features.

## Problem statement

The task is binary classification. The target `Heart_Disease` records whether a respondent has ever been told they have coronary heart disease. Survey-based risk screening can help prioritise people for follow-up. Because only about 8 % of respondents are positive, accuracy alone is misleading, and the project reports precision, recall, PR-AUC and ROC-AUC.

## Dataset

- **Source:** CDC Behavioral Risk Factor Surveillance System survey data, via the cleaned copy `CVD_cleaned.zip` in the public repository [zoeb-ali/Cardiovascular-disease-risk-prediction](https://github.com/zoeb-ali/Cardiovascular-disease-risk-prediction) (accessed 11 December 2026). That repository names BRFSS 2022 as the origin; the survey year of this cleaned file has not been independently verified.
- **Size:** 308,774 rows and 19 variables; 308,771 rows after removing exact duplicates and missing targets (notebook 01, cell 13).
- **Class balance:** 283,803 negative (91.9 %) and 24,971 positive (8.1 %) respondents.
- **Second notebook:** `02_mlp_final_processed_features.ipynb` uses `CVD_Processed.csv`, a processed version of the same data with 29 columns including engineered features.
- **Licence:** BRFSS data are published by the CDC; the cleaned copy carries no stated licence. The data is not redistributed here. See [`data/README.md`](data/README.md).

## Methodology

1. Exact duplicate rows and rows with a missing target were removed.
2. Engineered columns (scores, ratios, interaction terms, `BMI_Category`, `Sex_Female`) were dropped because they are deterministic combinations of the original fields. `Weight_(kg)` was dropped because it is determined by BMI and height (correlation with BMI 0.86).
3. Numeric variables with skewness above 1 on the training set (BMI, alcohol, fruit, green vegetable and fried potato consumption) were transformed with `log1p` and standardised; height was standardised only. Ordinal fields (general health, age category) were standardised, checkup frequency was one-hot encoded, and binary flags were passed through. All transformations were fitted on the training set only, giving 21 input features.
4. Class weights {0: 0.544, 1: 6.182} were applied in training.
5. An optimiser search compared SGD with momentum, RMSprop, Adam, AdamW and Nadam at two learning rates each, with early stopping on validation PR-AUC.
6. The decision threshold was chosen on the validation set to maximise F1.

Table 1. Final model configuration (notebook 01, saved run).

| Setting | Value |
|---|---|
| Hidden layers | 64, 32 units, ReLU |
| Dropout | 0.2 |
| Optimiser | AdamW, learning rate 0.001 |
| Loss | binary cross-entropy with class weights |
| Model selection metric | validation PR-AUC |
| Decision threshold | 0.714 (validation, maximum F1) |

Baselines: logistic regression with a tuned threshold, and a majority-class predictor.

## Evaluation protocol

- Stratified split: 185,262 training, 61,754 validation and 61,755 test rows, positive rate 0.0809 in each.
- Random seed 42 for the split.
- Metrics: ROC-AUC and PR-AUC (threshold-free), plus accuracy, balanced accuracy, precision, recall, specificity, F1 and Matthews correlation coefficient (MCC) at the chosen threshold. PR-AUC is the primary metric because the positive class is rare.
- The test set was evaluated once, after all choices were made on the validation set. Bootstrap 95 % confidence intervals are reported for the main metrics.

## Results

Cell numbers count from 1.

Table 2. Test-set results (n = 61,755; 4,994 positive), notebook 01, cell 24.

| Model | Threshold | Accuracy | Balanced acc. | Precision | Recall | Specificity | F1 | MCC | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| MLP (tuned threshold) | 0.714 | 0.8634 | 0.6979 | 0.2961 | 0.5004 | 0.8953 | 0.3720 | 0.3141 | 0.8393 | 0.3152 |
| MLP (threshold 0.50) | 0.500 | 0.7057 | 0.7661 | 0.1942 | 0.8382 | 0.6940 | 0.3154 | 0.3044 | 0.8393 | 0.3152 |
| Logistic regression | 0.712 | 0.8603 | 0.6989 | 0.2910 | 0.5064 | 0.8914 | 0.3696 | 0.3119 | 0.8381 | 0.3126 |
| Majority class | 0.500 | 0.9191 | 0.5000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0809 |

Table 2a. Bootstrap 95 % confidence intervals for the tuned MLP on the test set, notebook 01, cell 26.

| Metric | Estimate | 95 % CI |
|---|---|---|
| ROC-AUC | 0.839 | 0.835 to 0.844 |
| PR-AUC | 0.315 | 0.304 to 0.328 |
| Recall | 0.500 | 0.487 to 0.512 |
| Precision | 0.296 | 0.286 to 0.306 |

Table 3. Test results of the second notebook, which uses the processed features and selects a smaller network (one hidden layer of 32 units), notebook 02, cell 25.

| Model | Threshold | Accuracy | Balanced acc. | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| MLP, 32 units | 0.714 | 0.8601 | 0.7036 | 0.2931 | 0.5168 | 0.3741 | 0.8400 | 0.3170 |

![Class distribution](figures/target_class_distribution.png)

Figure 1. Distribution of the target variable (notebook 01, cell 7).

![Threshold selection](figures/validation_threshold_selection.png)

Figure 2. Precision, recall and F1 against the decision threshold on the validation set; the dashed line marks the chosen threshold (notebook 01, cell 23).

![Test evaluation](figures/confusion_matrix_roc_pr_test.png)

Figure 3. Test-set confusion matrices, ROC curve and precision-recall curve for the MLP and logistic regression (notebook 01, cell 25).

**Reproducibility check.** Notebook 01 was re-run end to end on 11 December 2026 (Python 3.13, TensorFlow 2.22, CPU); the output is saved in `results/rerun_2026-12-11.txt`. The optimiser search selected SGD with momentum instead of AdamW, because the top settings differ by less than 0.002 in validation PR-AUC. The threshold-free test metrics matched within 0.001 (ROC-AUC 0.8388, PR-AUC 0.3149). The validation-chosen threshold moved from 0.714 to 0.703, so the threshold-dependent metrics shifted (recall 0.4868, precision 0.3018).

## Discussion and limitations

- The MLP ranks risk reasonably well (ROC-AUC about 0.84), but at the chosen threshold about seven in ten positive predictions are false positives. The threshold sets the trade-off: 0.50 finds 84 % of positive cases at much lower precision.
- Logistic regression is almost as good, so the neural network adds little over a linear model on these features.
- The data is self-reported, cross-sectional survey data. It shows association, not cause, and may contain reporting bias.
- The cleaned file's exact survey year and processing steps come from a third-party copy and were not independently verified.
- This is a student project and not a clinical tool.

## How to reproduce

1. Clone the repository and create an environment with Python 3.13.
2. `pip install -r requirements.txt`
3. Run `notebooks/01_mlp_training_brfss_cleaned.ipynb` from top to bottom. It downloads `CVD_cleaned.zip` from the repository named above. A full run took under 10 minutes on a 4-core CPU.
4. `notebooks/02_mlp_final_processed_features.ipynb` needs the processed `CVD_Processed.csv`, which is not public; see [`data/README.md`](data/README.md).

## Project structure

```
heart-disease-risk-mlp-brfss/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── notebooks/
│   ├── 01_mlp_training_brfss_cleaned.ipynb
│   └── 02_mlp_final_processed_features.ipynb
├── data/
│   └── README.md
├── figures/
└── results/
    ├── metrics.md
    └── rerun_2026-12-11.txt
```

## References

1. Centers for Disease Control and Prevention. (2022). *Behavioral Risk Factor Surveillance System survey data*. U.S. Department of Health and Human Services. https://www.cdc.gov/brfss/
2. zoeb-ali. (n.d.). *Cardiovascular-disease-risk-prediction* [GitHub repository]. https://github.com/zoeb-ali/Cardiovascular-disease-risk-prediction (accessed 11 December 2026).
3. Abadi, M., et al. (2015). *TensorFlow: Large-scale machine learning on heterogeneous systems*. https://www.tensorflow.org/

## Author and acknowledgements

Aavash Bhandari, AI & Big Data, College of Global AI Convergence, Seoul Christian University. Data preparation, modelling, code and analysis are his own work.
This was a team capstone; thanks to teammates Panthi Nirmal, Silwal Prajjwol and Poudel Sandesh for writing the project report.
Supervised by Prof. Kishor Kumar Adhikari.

## Licence

The code is released under the [MIT License](LICENSE). The data keeps its own terms and is not included here.
