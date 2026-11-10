# Full lab-based project scope

> **Execution update:** implementation, model training and final evaluation are complete. This document retains the original plan. See [experiment coverage](EXPERIMENT_COVERAGE.md) for actual scope, adaptations and evidence; [results](../reports/FINAL_RESULTS.md) for outcomes.


The approved project is binary classification with Logistic Regression, SVM and Decision Tree. The broad lab coverage below records the approved experimental curriculum; actual completed/adapted work is indexed separately and does not require combining incompatible transformations into one pipeline.

## Teaching format

Each notebook follows the lab style: objectives, concept and motivation, data/inputs, ready-made library implementation, table/figure, interpretation, decision, limitations and takeaway questions. Experiments must state their sample size, split, metric, seed, runtime and whether they are exploratory.

## Dataset-specific adaptation

Current source is the near-balanced 58,645-row phishing benchmark (111 numeric predictors; target phishing=0/1). The previous bank dataset is superseded. Raw category encoding, event aggregation and deliberately imbalanced data are labeled synthetic teaching examples only. Do not force SMOTE or categorical transformations onto every predictor. Feature-engineering candidates: component-presence/sentinel flags, meaningful count/length ratios, selected interactions; derive denominators safely. Original labels and values remain unchanged. No full timestamps/domain IDs are supplied.

## Lab 2 — Data preparation

- Data dictionary, shape, dtypes, distributions, class balance, quality dimensions and raw-data preservation.
- Review impossible values, -1 sentinels, blanks, duplicates, source collection differences and external-feature availability.
- CSV/SQLite round trip as a formatting demonstration.
- Interpret -1 per field; compare justified missingness/sentinel strategies and mean/median/KNN imputation where meaningful. Raw-category encoding and artificial missingness only in explicitly labeled demonstrations.
- IQR and DBSCAN flags, human review table, compare justified treatments; no automatic deletion of plausible records.
- Equal-width/equal-frequency binning and smoothing by mean/median/boundary; regression smoothing as visualization rather than changing the target.
- Random versus stratified prototyping samples; use training-only subsets.
- Meaningful feature engineering: absent-component flags, ratios of URL/component lengths or symbol counts, and selected interactions. No bank-specific features apply.
- Decomposition/aggregation: explain the lack of full dates and client/event IDs. Use an isolated simulated example if needed; do not fabricate project observations.
- Raw/MinMax/Standard/Robust scaling; label versus one-hot encoding; unknown-category handling.
- Dummy baseline and accuracy paradox; under/oversampling, SMOTE/SMOTENC, partial ratios, combined sampling, class weights and threshold tuning. SMOTENC must mark all categorical/binary features correctly and run after appropriate numeric imputation/scaling, before final one-hot encoding. Plain SMOTE on one-hot columns is an educational limitation experiment.
- Explain scaling/selection/resampling leakage with isolated deliberate-error examples; keep incorrect examples out of official comparisons.
- Pipeline export and data-preparation decision log.

## Lab 3 — Feature selection

- Constant/quasi-constant, duplicated and highly correlated predictors; numeric correlation and VIF with interpretation.
- Pearson, ANOVA, chi-square (nonnegative training inputs), mutual information.
- SelectKBest/SelectPercentile and cross-validated subset size.
- Forward/backward selection, RFE and RFECV; bounded budgets and nested preprocessing for honest evaluation.
- L1 embedded selection and decision-tree feature use. Random-forest selection may be an auxiliary selector, not an added official finalist.
- Permutation importance, correlated-feature caveats, bootstrap selection stability.
- PCA explained variance and 2-D projection; distinguish extraction from original-feature selection.
- Baseline vs selection, selected-feature agreement, noise probes, curse of dimensionality and XOR interaction examples.
- Compare performance, feature count, runtime and interpretability. Explain encoded-column selection vs selection of an entire original categorical variable.

## Lab 5 — SVM

- Geometry, decision function, maximum margin and support vectors on labeled 2-D examples.
- C trade-off, linear/poly/RBF/sigmoid, gamma/degree/coef0, explicit feature mapping vs kernels.
- Scaling sensitivity; LinearSVC vs linear SVC vs SGD hinge.
- Grid/randomized search, learning/validation curves, support-vector counts and runtime scaling.
- Probability calibration: calibrate the whole preprocessing+SVM pipeline within calibration folds. Calibrate LinearSVC only if probabilities are needed.
- Nystroem/RBFSampler as bounded optional scalable-kernel experiments.
- Feature-selection+SVM, class weights, thresholds, high-dimensional synthetic demonstration.
- Multi-class OvO/OvR only in an isolated demonstration: the project target has two classes. SVR is outside this classification project's scope.

## Lab 6 — Logistic Regression and transferable linear-model ideas

- Sigmoid, log-odds, predicted probabilities, coefficients and odds ratios; statistical inference with statsmodels as a separate analysis with its assumptions.
- L1/L2/Elastic Net, C, solver comparison, class weights, thresholds and calibration.
- SGD log-loss convergence with/without scaling.
- Interaction/polynomial features plus regularization; collinearity, noise and duplicate predictors, bootstrap coefficient stability and learning curves.
- Log/Yeo-Johnson only for appropriate inputs, learned inside training folds.
- Continuous-target linear, polynomial and nonlinear regression, dollar-error metrics and SVR are excluded from the official classification comparison. Explain regression vs classification in the introduction.

## Lab 7 — Decision Trees

- Root/internal/leaf nodes, binary recursive partitioning, axis-parallel boundaries, if–then rules.
- Gini/entropy, stump/root comparisons and numeric thresholds; explain gain ratio/CHAID conceptually rather than claiming CART implements them.
- Progressive depths, unrestricted overfitting, pre-pruning grids, cost-complexity post-pruning.
- Derive data-dependent pruning candidates inside the relevant training partition; avoid leaking validation labels into candidate construction.
- Feature importance, validation permutation importance, individual decision paths.
- Scaling invariance, encoding comparison, supported native missing-value behavior vs imputation.
- Bootstrap instability, diagonal-boundary illustration, runtime curves; optional ensemble demonstration separate from official ranking.
- Regression trees are excluded from the project target.

## Delivery phases

- Phase 0 (current): repository, raw/working data, split files, provenance, protocol and notebook outlines.
- Phase 1: EDA, quality report and majority baseline.
- Phase 2: preprocessing/imbalance/selection experiments.
- Phase 3: three-model tuning and frozen finalist comparison.
- Phase 4: interpretation, complete pipeline persistence, new-record/batch prediction and final report.

Models and performance tables are now populated; consult reports/FINAL_RESULTS.md. Heavy wrapper, RFECV and kernel experiments may use recorded representative training-only subsets. Finalists use the agreed full development data.
