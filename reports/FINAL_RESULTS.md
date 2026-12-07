# Results and methodology — completed project

This file preserves the historical three-model test evaluation. The newer [all-classifier development comparison](classification_expansion/RESULTS.md) covers 11 families and is reported separately; it does not replace these held-out test results.

## Task and data

Classify a precomputed website feature vector as legitimate (0) or phishing (1). Published small variant: 58,645 rows, 111 source predictors, 52.26% phishing and 47.74% legitimate. Source balance was not manufactured locally. This benchmark distribution does not represent real deployment prevalence.

## Data split and leakage controls

Train 35,187; validation 11,730; final test 11,728. SHA-256 predictor groups are disjoint across partitions; identical vectors including conflicting labels stay together. Raw data are preserved, labels/IDs are excluded from model input, and all learned operations are fit within training folds. No raw domain or full timestamp is available, so domain/time generalization remains unmeasured.

## Experimental coverage

- 171 completed common experiment configurations: 57 per family, each with five grouped folds on a common ~1,600-row training sample.
- Separate forward/backward and grouped RFE-count searches on ~600 training rows; scores explicitly labeled exploratory.
- Nine nested-CV outer results (three families × three outer folds, three inner folds).
- Exhaustive 63 subsets × three families on ~300 training rows; selected maxima are search-optimistic.
- 20 selection/coefficient stability bootstraps and 30 unrestricted-tree structural bootstraps.
- Per-family model-specific experiments, calibrated and uncalibrated probability checks where valid, interpretation, timing and synthetic mechanism demonstrations.
- Official tuning: eight candidates per family × five grouped folds = 120 full-training CV fits, followed by one training-only refit of each selected pipeline. Parameter grids are in scripts/train-finalists.py; exploratory effects are recorded rather than all stacked into a single final model.

The exact full-data SVC grid was stopped **before test access** due computational cost. Exact kernels were compared in bounded training experiments. Full-training SVM candidates are LinearSVC and Nystroem RBF approximation + LinearSVC. This is documented budget adaptation, not test-driven selection.

## Final configurations

- Logistic Regression: semantic sentinel handling, median imputation + indicators, StandardScaler, L2 liblinear, C=0.1; no additional feature selector won its bounded official grid.
- SVM: same preprocessing, Nystroem RBF mapping (gamma=0.01, 300 components), LinearSVC C=10.
- Decision Tree: same semantic/imputation processing, no scaling; Gini, unrestricted maximum depth with min_samples_leaf=20.
- ASN raw numeric code is excluded by the default preprocessing (encoded alternatives were compared). Structural -1 values are represented by neutral values plus component-absence flags; unavailable external lookups are imputed with missingness indicators. These conventions are audited modeling assumptions.
- Logistic Regression/tree each receive 122 transformed columns. SVM maps these to 300 kernel-approximation components. These are transformed components, not 300 original features.

## Selection before final test

Winner **SVM** was selected by highest full-training grouped-CV average precision, with validation F1 as a tie-breaker. The freeze record and models were committed in **616932f before test evaluation**. Validation supplied each exact fitted pipeline's threshold; models were not then refitted on validation. The winner has CV AP 0.97742. Best-grid CV scores are selection-optimistic; nested-pilot results are reported separately.

## Held-out results

| Model | Accuracy | Precision (1) | Recall (1) | Specificity (0) | F1 (1) | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 90.08% | 90.65% | 90.32% | 89.80% | 90.49% | 96.47% |
| SVM | 91.89% | 92.74% | 91.66% | 92.14% | 92.20% | 97.66% |
| Decision Tree | 92.73% | 91.85% | 94.47% | 90.82% | 93.14% | 96.75% |

**Decision Tree has the highest held-out accuracy and F1. SVM has the highest held-out average precision and remains the preselected winner under the declared rule.** Neither criterion should be silently substituted for the other after viewing test results. Average precision is sklearn's PR summary, not trapezoidal PR area.

Per-class metrics and confusion matrices are saved separately. For SVM, phishing recall and legitimate recall are both around 92%, showing no large majority-class collapse in this test; this is not a general proof of fairness. Thresholded performance and ranking performance measure different things.

## Reproducibility and artifacts

Executed notebooks, a combined project notebook, tables, figures, three small fitted pipelines, metadata/checksums, split manifests and a version-locked Windows Python 3.12 environment are tracked in the private repository. The notebooks display cached expensive experiment results and execute concise teaching examples; scripts reproduce the recorded searches. New predictions require all 111 source feature columns. The final evaluator retains saved results rather than opening the test repeatedly.

## Limitations and next academic step

Historical benchmark and selected source collections; no live URL feature extractor; no future-time/domain-independent external validation; potential source/lookup artifacts; many exploratory comparisons and small pilot samples; convergence/constant-feature warnings are retained in tables; no claim that every experiment improves accuracy. Synthetic regression/multiclass/imbalance examples are outside the official binary comparison. The supplied professor's template has now been used to prepare the [CSC3303 Word report](course/Phishing_Classification_CSC3303_Report.docx), with all four pages visually reviewed. It is ready for student review; no instructor submission has been made.

## Uncertainty supplement

Added after the frozen evaluation, using only saved test predictions: 400 predictor-group bootstrap replicates, percentile 95% intervals. SVM accuracy: 91.40–92.39%; AP: 97.41–97.91%. Decision Tree accuracy: 92.24–93.22%; AP: 96.31–97.14%. Paired tree minus SVM accuracy difference: +0.84 percentage points (95% interval +0.35 to +1.31); AP difference: -0.90 points (-1.30 to -0.55). These results describe fixed models on the available held-out population, not future websites or retraining uncertainty. They do not change the predeclared AP winner. No new test inference, fitting or threshold tuning was performed. See tables/confidence_intervals.csv, tables/paired_model_differences.csv and uncertainty_analysis.json.
