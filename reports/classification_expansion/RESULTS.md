# Expanded classification development results

All five supplied lab notebooks were inventoried. Eleven classifier families and their implemented variants/wrappers are included, with a majority dummy baseline.

## Full-training comparison

Every entry uses all 35,187 training records, the same three grouped CV folds, and default thresholds fixed before validation. The 11,730-record validation set has been used in prior project development; these are development diagnostics, not fresh test results.

| Model | CV AP | Validation accuracy | Validation F1 | Validation AP | Converged |
|---|---:|---:|---:|---:|---|
| Random Forest | 0.98600 | 93.75% | 94.06% | 0.98663 | True |
| Bagging Trees | 0.98562 | 94.60% | 94.85% | 0.98663 | True |
| Gradient Boosting | 0.98125 | 92.72% | 93.07% | 0.97981 | True |
| K Nearest Neighbours | 0.97819 | 93.62% | 93.86% | 0.97946 | True |
| Neural Network MLP | 0.97775 | 91.69% | 92.12% | 0.97812 | True |
| SVM RBF approximation | 0.97664 | 91.74% | 92.15% | 0.97622 | True |
| Decision Tree | 0.96615 | 92.63% | 92.97% | 0.96810 | True |
| Logistic Regression | 0.96539 | 89.76% | 90.27% | 0.96348 | True |
| LinearSVC | 0.96532 | 89.81% | 90.36% | 0.96361 | True |
| SGD logistic | 0.95938 | 89.68% | 90.08% | 0.96197 | True |
| SGD hinge | 0.95834 | 89.97% | 90.42% | 0.96231 | True |
| Perceptron | 0.94130 | 87.46% | 87.54% | 0.95211 | True |
| Gaussian Naive Bayes | 0.90224 | 58.52% | 34.82% | 0.89944 | True |
| Dummy majority baseline | 0.52258 | 52.26% | 68.65% | 0.52259 | True |

Random Forest is the development selection under the fixed training-CV AP rule. Bagging leads validation accuracy/F1 at default thresholds; the small CV AP gap is not proof of universal superiority. Gaussian Naive Bayes performs poorly at its default operating point on these features; the result was retained rather than tuned against validation.

## Bounded exact kernels and wrappers

These 12 settings share the same approximately 6,000 training records. Two reference models are trained on that exact subset. Never mix their leaderboard with the full-training table.

| Model | Training rows | CV AP | Validation AP | Converged |
|---|---:|---:|---:|---|
| Logistic reference | 6000 | 0.96518 | 0.96141 | True |
| Approximate SVM reference | 6000 | 0.97481 | 0.97385 | True |
| Exact SVC linear | 6000 | 0.96442 | 0.96032 | False |
| Exact SVC rbf | 6000 | 0.96730 | 0.96428 | True |
| Exact SVC poly degree 2 | 6000 | 0.97020 | 0.96361 | True |
| Exact SVC poly degree 3 | 6000 | 0.97163 | 0.96656 | True |
| Exact SVC sigmoid | 6000 | 0.91845 | 0.90644 | True |
| One versus Rest SVC | 6000 | 0.96730 | 0.96428 | True |
| One versus One SVC | 6000 | 0.96730 | 0.96428 | True |
| Sigmoid calibrated SVC | 6000 | 0.96499 | 0.96178 | True |
| Isotonic calibrated LinearSVC | 6000 | 0.96501 | 0.96076 | True |
| SVC built in probability | 6000 | 0.96730 | 0.96428 | True |

Exact linear SVC hit the declared 50,000-iteration budget; its convergence warning remains visible. SVC probability=True uses internal calibration without group control and is teaching-only. Explicit sigmoid/isotonic calibration refits the whole preparation pipeline inside grouped inner folds. OvR/OvO are strategies, not additional independent classifier families.

## Reproducibility and scope

[Source mapping](lab_classifier_inventory.json), [experiment plan](plan.json), [summary](summary.json), [notebook execution](notebook_verification.json), [local persisted-model parity](exported_models.json). The original fitted models and test scores are unchanged. No new test predictions or website/Gmail edits were performed. The old Word paper remains the historical three-model report.
