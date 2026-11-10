# Frozen evaluation protocol

## Main educational comparison

Use seed 42. Group by a SHA-256 hash of the 19 original predictor values, excluding duration and target. Identical predictors stay together, even if targets conflict. Allocate groups reproducibly within group-level label strata to approximately 60/20/20. Keep source-row identifiers and group IDs as metadata only. This is a reproducible group-stratified split, not a claim that client identities are known: no client identifier exists.

Before training, verify row coverage, disjoint row IDs, disjoint predictor groups, no duration in predictors, valid binary labels and sensible class counts. Save exact counts and hashes. Do not delete the 12 duplicate records without investigating their meaning.

Use StratifiedGroupKFold on training groups for selection, tuning and preprocessing comparisons. All learned operations (imputation, scalers, encoders, PCA, selectors, resampling) belong inside the CV pipeline. A wrapper/selector's internal CV must also respect grouping and preprocessing boundaries; otherwise label that result exploratory rather than unbiased. Derive missing-value strategies from training information.

## Selection rule

Primary tuning metric: average precision (the sklearn summary of the precision–recall curve; report the definition). Secondary: F1, recall, precision, ROC-AUC, balanced accuracy and runtime. Do not pick a model by accuracy alone.

After training-CV tuning, fit each family's finalist on training and choose its F1-maximizing threshold on validation only. Rank model families by development CV average precision, use validation F1 as supporting evidence, and prefer a simpler/faster model for practically similar scores. Record and freeze the winner and all thresholds before viewing test predictions. Evaluate the three frozen finalists on test once for the report, without changing the selected winner based on test rankings. Initial final evaluation retains training-only fitted models so validation thresholds apply to the same fitted predictors. Later deployment refitting on train+validation requires out-of-fold calibration/threshold selection and a separately documented protocol.

Use the same folds and recorded search budgets for fair comparisons. Nested CV and bootstrap uncertainty are optional bounded robustness analyses. Never resample validation or test. Permutation importance on validation supports design choices; test explanations happen after freezing and must not prompt retuning.

## Chronological sensitivity experiment

The source is ordered by date but supplies no complete per-record date. Reserve the final approximately 20% of ordered records as future-period holdout and earlier records for development in a separate experiment. Use forward/blocked validation, report actual class distributions and repeated predictor groups, and document any boundary-group exclusion. Month alone is not a complete timestamp. This experiment estimates order-based temporal robustness, not an exact date-based deployment evaluation. Keep its artifacts and conclusions separate from the main randomized educational comparison.

## Artifacts

Store configuration, split manifest, source SHA-256, seeds, environment versions, search results, selection decisions and final metrics. Model files contain the whole fitted pipeline. Exclude local credentials and large binary model artifacts from Git.
