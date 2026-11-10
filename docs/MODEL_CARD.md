# Model card

Educational binary classification of pre-extracted website features: 0 legitimate, 1 phishing. Source: Kaggle ashiksanyo/phishing-websites-dataset, publisher's dataset_small.csv, 58,645 rows and 111 predictors. Class shares are 47.74% and 52.26%; benchmark balance does not establish absence of bias or real-world prevalence.

The 60/20/20 split keeps identical predictor groups together. Preprocessing, feature exploration and fitting use training data; threshold selection uses validation. Finalists and the AP selection criterion were frozen before a single final test evaluation. See reports/frozen_finalists.json for hashes and reports/FINAL_RESULTS.md for metrics. SVM leads AP (0.9766); Decision Tree leads accuracy (0.9273) and F1 (0.9314). Do not claim a universal winner.

Final pipelines: structural sentinel handling, median imputation with missingness indicators, and removal of opaque ASN ID. Logistic Regression uses scaling and L2 regularization; SVM uses scaling, a 300-component RBF Nystroem approximation and LinearSVC; Decision Tree uses Gini and minimum leaf size 20. Final selectors pass all retained features through. The input interface still expects the original 111 columns to preserve the frozen schema.

No live URL feature extraction, production security assessment, temporal holdout, independent domain validation, demographic fairness audit or operational probability calibration has been performed. Duplicate grouping cannot rule out overlap by source/domain that is not identifiable in the released feature table. Do not use the educational label as a guarantee that opening a URL is safe.

Confidence intervals use 400 predictor-group bootstrap replicates of already saved test predictions. They condition on fixed fitted models and the available test sample; they omit training uncertainty and future distribution shift. No refitting, threshold changes or model selection on test results occurred. Inputs outside training ranges are flagged; missing columns, nonnumeric or nonfinite values are rejected. Uploaded inputs are not used for training.
