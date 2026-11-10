# Models and input features

> **Execution update:** implementation, model training and final evaluation are complete. This document retains the original plan. See [experiment coverage](EXPERIMENT_COVERAGE.md) for actual scope, adaptations and evidence; [results](../reports/FINAL_RESULTS.md) for outcomes.


Status: implemented, trained and evaluated. The original experimental design below is retained for traceability; final choices and evidence are in the results report.

## Official model families

| Family | Initial model | Main tuning experiments | Why include it? |
|---|---|---|---|
| Logistic Regression | StandardScaler + LogisticRegression (L2) | C, L1/L2/Elastic Net with compatible solvers, interactions, validation threshold | Fast interpretable baseline; coefficients, odds ratios and probabilities |
| Support Vector Machine | StandardScaler + LinearSVC | Linear vs bounded RBF/poly/sigmoid SVC searches; C/gamma/degree; calibration if probabilities needed | Compare linear and nonlinear separation; particularly relevant to Lab 5 |
| Decision Tree | DecisionTreeClassifier | Gini/entropy, depth, minimum leaf size, cost-complexity pruning | Explainable rules and nonlinear interactions; scaling unnecessary |

Preprocessing comes before these steps: field-specific -1 sentinel interpretation, justified imputation and optional feature selection. Binary flags are not automatically treated as continuous counts. Raw counts and continuous measurements are scaled for Logistic Regression/SVM. No mandatory resampling: source classes already meet the approved balance range.

DummyClassifier is a baseline, outside the official three-model competition. Internal variants of SVM are one family, not extra official model families. Calibrate the full pipeline within folds if probability output is required.

## Inputs

All **111 original predictors** are initially candidates, preserving an all-feature baseline. A feature availability/quality audit happens before the first model is fitted. The target `phishing` is always excluded from input, as are source_row_id and group_id. No manual claim of which features are best has been made.

| Group | Exact count | Examples | Meaning |
|---|---:|---|---|
| Whole-URL properties | 19 | length_url, qty_dot_url, qty_hyphen_url, qty_at_url, qty_tld_url | Length and counts of symbols/TLD properties |
| Domain properties | 21 | domain_length, qty_vowels_domain, domain_in_ip, server_client_domain | Domain structure and indicators |
| Directory properties | 18 | directory_length, qty_slash_directory | URL directory structure |
| File properties | 18 | file_length, qty_dot_file | File portion of URL |
| Parameter properties | 20 | params_length, qty_params, tld_present_params | Query-parameter structure |
| Indicators and external measurements | 15 | email_in_url, time_response, domain_spf, asn_ip, time_domain_activation, time_domain_expiration, qty_ip_resolved, qty_nameservers, qty_mx_servers, ttl_hostname, tls_ssl_certificate, qty_redirects, url_google_index, domain_google_index, url_shortened | Flags, resolving/lookup metrics and service-derived information |

Counts above follow CSV column organization; the paper groups email_in_url under URL properties, so its conceptual grouping differs slightly. The exact CSV header is authoritative and is stored in config/features.json. Field descriptions and source tables are linked from docs/DATA_SOURCE.md.

## Selection experiments and engineered candidates

Compare each model with all approved original features against a training-CV-selected subset. Methods: constant/redundancy filtering, ANOVA, nonnegative-input chi-square, mutual information, forward/backward selection, RFE/RFECV, L1 or tree-based selection; PCA is a separate extraction experiment. Bound costly searches and record training-only sample sizes. Keep selection inside folds and report original versus transformed feature counts.

Engineered candidates evaluated in the bounded experiments: absent-component flags where -1 is documented as absence; safe symbol-count/length ratios; directory/file/parameter length ratios; and selected interactions. No invented columns derived from labels or post-outcome information. The numeric category asn_ip should be audited as an identifier-like code rather than assumed to be an ordered quantity.

Some external measurements depend on services that may change or be unavailable today. The training task consumes precomputed features, not raw URLs. The final input subset depends on availability, leakage audit and CV results. A live URL-to-feature collector would be a separate implementation task.

## Project sections surrounding the models

EDA and quality report → sentinel handling/preprocessing → scaling/encoding demonstrations → feature engineering and selection/PCA → three-model tuning → validation thresholds/calibration → frozen test comparison → explainability → save/load full pipeline and batch prediction. Full expanded lab coverage remains in docs/PROJECT_SCOPE.md. These sections are implemented; conditional and synthetic adaptations are identified in the completion index.

## Winner rule

Tune the three families on the same training folds. Use CV average precision as primary ranking evidence, validation F1 as supporting evidence, and simplicity/runtime for practically similar results. Freeze configurations and validation-selected thresholds before test evaluation. Report precision/recall/F1 for both classes, balanced accuracy, ROC-AUC, average precision and confusion matrices. Balance alone does not guarantee equal error rates.
