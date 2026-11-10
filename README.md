# Phishing Website Classification

مشروع تصنيف المواقع إلى مواقع سليمة ومواقع تصيّد، مع مقارنة Logistic Regression وSVM وDecision Tree واختيار الأفضل وفق تقييم موحد.

**الحالة:** البيانات والتقسيم والتوثيق وبيئة التشغيل جاهزة؛ نجح دفتر فحص البيئة بالبيانات الاصطناعية، ولم يبدأ تدريب نماذج المشروع. استُبدلت بيانات Bank Marketing لأنها لا تحقق شرط المستخدم لتقارب الفئات. النسخة السابقة محفوظة في تاريخ Git فقط.

## Dataset and verified balance

Downloaded from [Kaggle](https://www.kaggle.com/datasets/ashiksanyo/phishing-websites-dataset). We use the publisher's **dataset_small.csv** variant, not dataset_full.csv. Despite the filename, it has **58,645 records and 111 predictors** plus the target.

| Label | Meaning | Records | Share |
|---|---|---:|---:|
| 0 | Legitimate website | 27,998 | 47.74% |
| 1 | Phishing website | 30,647 | 52.26% |

The file meets the approved 40–60% class-share range **as published**. We did not create the balance by duplicating records or resampling the downloaded file. The publisher prepared this benchmark variant from selected collections; its prevalence should not be represented as the live internet's prevalence. Balance reduces majority-class dominance but does not guarantee unbiased or accurate predictions.

## Features and preparation

All source predictors are numeric counts, lengths, indicators or externally derived measurements. Examples: length_url, qty_dot_url, domain_length, domain_in_ip, email_in_url, time_response, time_domain_activation, tls_ssl_certificate, qty_redirects, and url_shortened. Features describe URL/domain/directory/file/parameter properties, DNS and external services.

The project predicts from these **precomputed features**; it does not yet extract them from a newly entered URL. External features must be available at prediction time and will be audited. No raw malicious page needs to be opened.

Inspection found no blank cells, but -1 values occur in several predictors. Investigate their meaning per feature (absent URL component versus unavailable measurement) before choosing treatment; never interpret every -1 as an ordinary count or blindly impute all of them. Counts and detailed column profiles are in data/column-profile.csv and data/splits/manifest.json. There are **1,240 extra exact duplicate rows**; they are retained and grouped together when splitting.

## Official three-model comparison

See [models and exact input-feature plan](docs/MODELS_AND_FEATURES.md) and [machine-readable feature list](config/features.json).

The [per-model experiment matrix](docs/PER_MODEL_EXPERIMENTS.md) maps 42 shared experiments and family-specific experiments to the five supplied labs, including homework extensions. This is a planned implementation checklist, not executed results.

| Model family | Experiments |
|---|---|
| Logistic Regression | L1/L2/Elastic Net, C, solvers, interactions, class weights, coefficients and odds ratios |
| SVM | Linear/RBF/poly/sigmoid kernels, C/gamma/degree, support vectors, scalable solvers and calibration |
| Decision Tree | Gini/entropy, depth and leaf constraints, pre/post pruning, rules and decision paths |

DummyClassifier is a baseline only. Additional algorithms may appear as educational demonstrations, outside the official three-model ranking.

## Frozen data split

| Partition | Records | Legitimate (0) | Phishing (1) |
|---|---:|---:|---:|
| Train | 35,187 | 16,799 | 18,388 |
| Validation | 11,730 | 5,600 | 6,130 |
| Test | 11,728 | 5,599 | 6,129 |

Approximately 60/20/20, seed 42, stratified at the identical-predictor-group level. Identical numeric predictor vectors stay together even if their labels differ. All three partitions meet the 40–60% requirement. Row IDs and group IDs are metadata, never predictors. The original source order is preserved in the raw file; no reliable temporal or domain identifier exists in this feature-only CSV, so no date/domain generalization claim is made.

Training uses five-fold StratifiedGroupKFold with preprocessing and feature selection inside training folds. Validation determines thresholds; test stays locked until finalists and the winner are frozen. Rank by CV average precision with validation F1 as supporting evidence, considering simplicity/runtime when scores are close. Report accuracy, balanced accuracy, precision, recall and F1 per class, confusion matrices, ROC-AUC, average precision and calibration when available. A majority-only classifier reaches just 52.26% accuracy on the full dataset.

## Repository layout

- data/raw/dataset_small.csv — unchanged Kaggle file.
- data/processed/phishing-project.csv — normalized line endings; source values retained, no learned transformations.
- data/splits/ — frozen train/validation/test CSVs, row mapping, source and split hashes.
- data/preview-10-records.csv — five records from each class for viewing, not a representative training sample.
- docs/PROJECT_SCOPE.md — full lab-based experimental scope.
- docs/EVALUATION.md — evaluation protocol and limitations.
- docs/DATA_SOURCE.md — provenance, feature interpretation and attribution.
- config/experiment.json — three-model specification and metrics.
- scripts/prepare-data.mjs — reproducible preparation and balance checks.
- notebooks/ — ordered notebook implementation plan.
- reports/ and models/ — future outputs, currently untrained.

## Reproduce preparation

From the repository root with Node.js installed, run: node scripts/prepare-data.mjs

Python 3.12.16 and 113 compatible packages have been installed and checked on Windows. Exact versions are recorded in requirements-lock.txt; requirements.txt lists direct dependencies. See [setup instructions](docs/SETUP.md) and the executed [environment-check notebook](notebooks/00_environment_check.ipynb). Preparation checks source schema, numeric values, binary labels, row coverage, disjoint predictor groups, and class balance in every partition. It does not fit scalers, selectors, samplers or classifiers.

## Lab coverage

Labs 2/3: quality, sentinel handling, scaling, feature engineering, filters/wrappers/RFE/embedded selection/PCA. Lab 5: SVM. Lab 6: Logistic Regression and transferable regularization/interaction concepts. Lab 7: Decision Trees. Regression and multi-class targets remain outside the main binary classification project. Since the source is already near-balanced and numerically encoded, artificial imbalance, raw-category encoding, and invented event logs are labeled demonstrations only.

## Attribution

Vrbančič, G. (2020). Phishing Websites Dataset, version 1. Mendeley Data. DOI: [10.17632/72ptz43s9v.1](https://data.mendeley.com/datasets/72ptz43s9v/1), **CC BY 4.0** as listed by the original repository. Kaggle mirror metadata lists its license as Unknown; the original dataset license and attribution are retained here.

Dataset paper: Vrbančič, G., Fister Jr, I., & Podgorelec, V. (2020). Datasets for phishing websites detection. Data in Brief, 33, 106438. https://doi.org/10.1016/j.dib.2020.106438
