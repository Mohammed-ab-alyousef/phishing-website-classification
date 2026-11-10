# Bank Marketing Classification

مشروع تعلم آلة لتوقّع اشتراك العميل في وديعة بنكية، مع مقارنة ثلاثة نماذج واختيار الأفضل بطريقة قابلة للتفسير وإعادة الإنتاج.

**الحالة الحالية:** إعداد المشروع والبيانات وخطة التجارب. لم تُدرّب النماذج بعد، ولا توجد نتائج أداء مزعومة.

## المشكلة والهدف

Binary classification of term-deposit subscription at the current campaign contact: `y=yes` is the positive class and `y=no` is the negative class. Predict without using the duration of the current call. `campaign` includes the current contact, so this is not a forecast before the whole campaign begins.

## البيانات

- Kaggle download: https://www.kaggle.com/datasets/henriqueyamahata/bank-marketing
- Original source: https://archive.ics.uci.edu/dataset/222/bank+marketing
- File: `bank-additional-full.csv`; 41,188 records, 20 original predictors and one target.
- Working copy: 19 original predictors after excluding `duration`; target remains yes/no.
- Original class counts: no=36,548; yes=4,640 (about 11.3% positive).
- `unknown` represents unavailable categorical information; `pdays=999` means no prior contact.
- Source rows are chronological (May 2008–November 2010). Preserve their order in the raw file.

## النماذج الثلاثة المعتمدة

| Model family | Planned experiments | Interpretation |
|---|---|---|
| Logistic Regression | L1/L2/Elastic Net, C, solver, class weights, thresholds, interaction features | Coefficients, odds ratios, calibration |
| Support Vector Machine | LinearSVC, SVC linear/RBF/poly/sigmoid, C/gamma/degree, scalable solvers | Margins, support vectors, permutation importance |
| Decision Tree | Gini/entropy, max depth, minimum leaf size, pre/post pruning | Tree diagram, if–then rules, decision path |

DummyClassifier is an evaluation baseline, not a fourth competing model. Other algorithms mentioned by the labs are optional educational comparisons, outside the official three-model ranking unless scope is explicitly expanded.

## تقسيم البيانات والتقييم

The default educational experiment uses approximately 60% training, 20% validation, 20% locked test data. Allocation is stratified by target at the predictor-group level with a reproducible seed (42). Identical predictor vectors are kept together, including when their labels differ. Exact counts are recorded in `data/splits/manifest.json`.

| Partition | Records | yes | no |
|---|---:|---:|---:|
| Training | 24,712 | 2,783 | 21,929 |
| Validation | 8,239 | 929 | 7,310 |
| Test | 8,237 | 928 | 7,309 |

Small differences from exact percentages preserve complete predictor groups.

- Training: fit transformations and run five-fold stratified group CV for model/feature/hyperparameter experiments. Pass the stored group IDs to CV; never use them as predictors.
- Validation: select thresholds and confirm finalists under a predefined rule.
- Test: evaluate the frozen three finalists once, after decisions are fixed. No tuning from test results.
- Select the winner by development CV average precision (PR-AUC summary), then validation F1 at a validation-chosen threshold; prefer simpler/faster models when differences are practically small. Report the winner's test results even if another finalist scores higher there.
- Report precision, recall, F1, balanced accuracy, ROC-AUC, average precision, confusion matrices, calibration where probabilities exist, and training/inference time.
- A separate chronological sensitivity experiment is planned. Random/group-stratified performance is not evidence of future-period generalization.

## محتوى المشروع

```text
data/raw/          Original Kaggle CSV, unchanged
data/processed/    Working CSV without duration; no learned transforms
data/splits/       Train/validation/test CSVs, group mapping, manifest
config/            Experiment specification
docs/              Full scope, lab mapping, data and evaluation decisions
scripts/           Reproducible preparation
notebooks/         Ordered notebook plan; implementation pending
reports/           Result table definitions and later figures/report
models/            Later saved complete pipelines (ignored by Git)
```

## خطوات التنفيذ

1. Understand the target, inspect data, document quality decisions.
2. Audit and reproduce the frozen data split.
3. Build leakage-free preprocessing and a majority baseline.
4. Compare preprocessing, imbalance handling, and feature-selection methods inside training CV.
5. Tune each of the three model families fairly with documented budgets.
6. Freeze finalists and thresholds; evaluate once on the held-out test set.
7. Explain predictions, save the complete pipeline, and write conclusions.

See [full scope](docs/PROJECT_SCOPE.md), [evaluation protocol](docs/EVALUATION.md), and [notebook guide](notebooks/README.md).

## إعادة تجهيز الملفات

From the repository root in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/prepare-data.ps1
```

This does not fit a model or learn transformations. Python libraries for the later notebooks are listed in `requirements.txt`; exact environment versions will be locked after the first verified training run.

## المصدر والترخيص

Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

UCI lists the dataset under CC BY 4.0: https://creativecommons.org/licenses/by/4.0/. Retain attribution. Working-copy changes: duration excluded, comma delimiter, reproducible split metadata. Repository privacy does not replace the dataset attribution requirements. Original documentation is retained in `docs/source-data-dictionary.txt`. No university lab notebooks are redistributed here.
