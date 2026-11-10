# Evaluation protocol — balanced phishing benchmark

## Dataset acceptance

Accept two-class data only when each class is between 40% and 60% of the original selected published file. Current counts: 27,998 legitimate and 30,647 phishing, 58,645 total. Every saved split must also meet that range. Balancing is not a guarantee against model bias; inspect precision/recall/F1 for each class and source-related artifacts.

## Split and leakage prevention

Seed 42. Hash the numeric 111-feature vector, excluding the target, into a group ID. Identical vectors stay in one partition, including conflicting labels. Hash-order groups within class strata and a separate mixed-label stratum to approximate 60/20/20. All source records are retained and assigned once. See manifest.json for exact counts and hashes. Source-row and group IDs are metadata only.

Use StratifiedGroupKFold (5 folds) on training data. Pass group IDs explicitly. Fit sentinel handling decisions, imputation, scaling, encoders where applicable, PCA, feature selectors and samplers within the relevant training fold. Wrapper/internal selection CV must respect groups and fit preprocessing within its own training boundaries; otherwise label those results exploratory. Preprocessing has now been fitted inside the recorded grouped searches; final models and checksums are saved.

Sentinel handling and external-service feature availability require an audit before modeling. There is no reliable full date or domain ID, so chronological/domain holdouts are not possible from this feature-only file. Report this limitation and reserve external/newer benchmark testing as future work.

## Three finalists and winner

Only Logistic Regression, SVM and Decision Tree enter the official ranking. DummyClassifier is a baseline. Primary training-CV tuning metric: average precision; report accuracy, balanced accuracy, precision/recall/F1 per class, ROC-AUC, average precision, confusion matrices and runtime. Add log loss/Brier/calibration when valid probabilities exist.

Tune on training CV, fit a finalist per family on training, select each threshold by validation F1, then freeze all configurations, thresholds and the winner before test evaluation. Winner is based on development CV average precision with validation F1 as supporting evidence, and simplicity/runtime for practically similar performance. Evaluate all three frozen finalists once on test and report results without choosing a new winner from test scores. Keep the same fitted models when applying validation-selected thresholds. Any later deployment refit needs a separate out-of-fold threshold/calibration protocol.

No mandatory rebalancing for this near-balanced benchmark. Under/oversampling, SMOTE and class weighting are bounded comparisons or explicitly artificial-imbalance teaching experiments on training only. Never resample validation/test. Calibrate the full preprocessing+model pipeline within calibration folds.

## Verification and reporting

Preparation script validates source shape, numeric schema, label codes, overall/split balance, row coverage and disjoint predictor groups. Save configurations, CV fold assignments, library versions, time, feature count and selection decisions. Heavy wrapper/kernel experiments can use documented training-only subsets; official finalists use the agreed full training partition.

## Execution record

The frozen-before-test decision is committed in 616932f. One-time final test results are in reports/final_evaluation.json. Full-data SVM uses LinearSVC or Nystroem+LinearSVC after bounded exact-kernel exploration; this budget choice was made before test access. No test-driven retuning followed.

## Execution record

The frozen-before-test decision is committed in 616932f. One-time final test results are in reports/final_evaluation.json. Full-data SVM uses LinearSVC or Nystroem+LinearSVC after bounded exact-kernel exploration; this budget choice was made before test access. No test-driven retuning followed.
