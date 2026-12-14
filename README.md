# Online Shoppers Purchase Prediction: a leak-free pipeline

Predicts whether a web session ends in a purchase (UCI *Online Shoppers
Purchasing Intention*, 12,205 sessions after de-duplication, 15.6% buyers).

![Precision-recall on the held-out test set](results/pr_curves.png)

## The leakage this project fixes

The first version oversampled the whole training set with SMOTE, then ran
feature selection and grid-search CV on the result. Synthetic buyers are
interpolated from real ones, so each validation fold held near-copies of
its own training rows and the CV score was inflated. Now every step
(encoding, selection, SMOTE, model) is inside one `imblearn` pipeline that is
re-fitted per fold, and SMOTE never touches validation or test rows.

| Model | CV ROC-AUC, old protocol | **CV ROC-AUC, leak-free** | **Test ROC-AUC** | Test PR-AUC | Test F1 |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.978 | **0.927** | **0.930** | 0.713 | 0.689 |
| SVM (RBF) | 0.931 | 0.907 | 0.914 | 0.678 | 0.665 |
| Logistic Regression | 0.911 | 0.901 | 0.907 | 0.665 | 0.657 |
| Soft voting (all three) | | 0.922 (OOF) | 0.930 | | 0.682 |

The leak-free CV score now predicts test performance (0.927 vs 0.930). The
old protocol overstated Random Forest by about 0.05 AUC. The decision
thresholds are chosen on out-of-fold *training* predictions to maximise F1,
not on the test set. Majority-class accuracy is 0.844, so PR-AUC and F1 are
the metrics that matter here.

## Run it

```bash
pip install -r requirements.txt
pytest -q                 # pipeline guards: SMOTE inside the pipeline, encoding before SMOTE, ...
python -m src.train       # tuning + evaluation -> results/metrics.json, results/pr_curves.png
```

`src/data.py` handles loading and the split, `src/pipeline.py` builds the pipeline (the step
order is explained in its docstring), and `src/train.py` handles tuning, the leakage comparison
and the plots.

## Data

UCI Machine Learning Repository: Sakar, C. O. & Kastro, Y. (2018). *Online
Shoppers Purchasing Intention Dataset*. CC BY 4.0, included in `data/`.

## Licence

Code © Kareem Zakaria, All Rights Reserved (see [LICENSE](LICENSE)).
