"""Write result-aware documentation and an honest per-experiment completion index."""
import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def write(file,content):
    path=ROOT/file;path.parent.mkdir(exist_ok=True,parents=True);path.write_text(content,encoding='utf8')


def main():
    evaluation=json.loads((ROOT/'reports/final_evaluation.json').read_text(encoding='utf8'))
    frozen=json.loads((ROOT/'reports/frozen_finalists.json').read_text(encoding='utf8'))
    comparison=pd.read_csv(ROOT/'reports/tables/final_test_comparison.csv')
    shared=pd.read_csv(ROOT/'reports/tables/shared_experiments.csv').drop_duplicates(['experiment_id','variant','family'],keep='last')
    assert shared.status.eq('completed').all()
    summary='| Model | Accuracy | Precision (1) | Recall (1) | Specificity (0) | F1 (1) | Average precision |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for _,row in comparison.iterrows():
        summary+='| '+row.family+' | '+' | '.join(f'{row[c]*100:.2f}%' for c in ['accuracy','precision','recall','specificity','f1','average_precision'])+' |\n'
    freeze_commit=subprocess.check_output(['git','log','--format=%h','--grep=freeze three full-training','-1'],cwd=ROOT,text=True).strip()
    report=f'''# Results and methodology — completed project

## Task and data

Classify a precomputed website feature vector as legitimate (0) or phishing (1). Published small variant: 58,645 rows, 111 source predictors, 52.26% phishing and 47.74% legitimate. Source balance was not manufactured locally. This benchmark distribution does not represent real deployment prevalence.

## Data split and leakage controls

Train 35,187; validation 11,730; final test 11,728. SHA-256 predictor groups are disjoint across partitions; identical vectors including conflicting labels stay together. Raw data are preserved, labels/IDs are excluded from model input, and all learned operations are fit within training folds. No raw domain or full timestamp is available, so domain/time generalization remains unmeasured.

## Experimental coverage

- {len(shared)} completed common experiment configurations: 57 per family, each with five grouped folds on a common ~1,600-row training sample.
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

Winner **SVM** was selected by highest full-training grouped-CV average precision, with validation F1 as a tie-breaker. The freeze record and models were committed in **{freeze_commit} before test evaluation**. Validation supplied each exact fitted pipeline's threshold; models were not then refitted on validation. The winner has CV AP {frozen['ranking'][0]['cv_average_precision']:.5f}. Best-grid CV scores are selection-optimistic; nested-pilot results are reported separately.

## Held-out results

{summary}
**Decision Tree has the highest held-out accuracy and F1. SVM has the highest held-out average precision and remains the preselected winner under the declared rule.** Neither criterion should be silently substituted for the other after viewing test results. Average precision is sklearn's PR summary, not trapezoidal PR area.

Per-class metrics and confusion matrices are saved separately. For SVM, phishing recall and legitimate recall are both around 92%, showing no large majority-class collapse in this test; this is not a general proof of fairness. Thresholded performance and ranking performance measure different things.

## Reproducibility and artifacts

Executed notebooks, a combined project notebook, tables, figures, three small fitted pipelines, metadata/checksums, split manifests and a version-locked Windows Python 3.12 environment are tracked in the private repository. The notebooks display cached expensive experiment results and execute concise teaching examples; scripts reproduce the recorded searches. New predictions require all 111 source feature columns. The final evaluator retains saved results rather than opening the test repeatedly.

## Limitations and next academic step

Historical benchmark and selected source collections; no live URL feature extractor; no future-time/domain-independent external validation; potential source/lookup artifacts; many exploratory comparisons and small pilot samples; convergence/constant-feature warnings are retained in tables; no claim that every experiment improves accuracy. Synthetic regression/multiclass/imbalance examples are outside the official binary comparison. The professor's research-report template is pending, so this is a completed technical project and evidence package rather than a claim of compliance with an unseen report rubric.
'''
    write('reports/FINAL_RESULTS.md',report)
    old=(ROOT/'README.md').read_text(encoding='utf8')
    begin=old.index('**الحالة:**');end=old.index('\n\n',begin)
    old=old[:begin]+'**الحالة:** اكتمل التنفيذ والتدريب والمقارنة والاختبار النهائي. جميع دفاتر المشروع مشغلة ومرفقة بالنتائج والرسومات. التقرير البحثي ينتظر نموذج الدكتور.'+old[end:]
    marker='## Dataset and verified balance'
    intro=f'''## ابدأ من هنا

- [الدفتر الكامل المشغّل](notebooks/Phishing_Classification_Project.ipynb)
- [التقرير القابل للفتح في المتصفح](reports/project_report.html)
- [النتائج والمنهجية والقيود](reports/FINAL_RESULTS.md)
- [فهرس التجارب المنفذة ومصادرها](docs/EXPERIMENT_COVERAGE.md)
- [تشغيل المشروع وإعادة إنتاجه](docs/SETUP.md)

### نتائج الاختبار النهائي

{summary}
**SVM هو الاختيار المثبّت مسبقًا حسب Average Precision. الشجرة أعلى في Accuracy وF1.** الاختيار تم قبل الاطلاع على الاختبار، ولم نغيّر المعيار بعد رؤية نتائجه. التدريب النهائي على 35,187 سجلًا؛ التحقق 11,730؛ الاختبار 11,728. التفاصيل والحدود موثقة في التقرير.

'''
    if '## ابدأ من هنا' not in old:
        old=old.replace(marker,intro+marker)
    old=old.replace('This is a planned implementation checklist, not executed results.','Execution status and evidence are now mapped in docs/EXPERIMENT_COVERAGE.md; the original matrix preserves the teaching plan.')
    old=old.replace('models/ — future outputs, currently untrained.','models/ — the three official fitted pipelines with metadata and checksums.')
    old=old.replace('reports/ and models/ — future outputs, currently untrained.','reports/ and models/ — completed results and three fitted pipelines.')
    old=old.replace('notebooks/ — ordered notebook implementation plan.','notebooks/ — executed modular notebooks and a combined project notebook.')
    old=old.replace('We did not create the balance by duplicating records or resampling the downloaded file.','We did not create the balance by duplicating records or resampling the downloaded file.')
    write('README.md',old)
    for file in ['docs/PROJECT_SCOPE.md','docs/PER_MODEL_EXPERIMENTS.md','docs/MODELS_AND_FEATURES.md']:
        text=(ROOT/file).read_text(encoding='utf8')
        note='> **Execution update:** implementation, model training and final evaluation are complete. This document retains the original plan. See [experiment coverage](EXPERIMENT_COVERAGE.md) for actual scope, adaptations and evidence; [results](../reports/FINAL_RESULTS.md) for outcomes.\n\n'
        if '**Execution update:**' not in text:
            lines=text.split('\n',1);text=lines[0]+'\n\n'+note+lines[1]
        text=text.replace('Status: design agreed; classifiers are not yet trained. The final winning model and feature subset will be chosen from development evidence, not assumed in advance.','Status: implemented, trained and evaluated. The original experimental design below is retained for traceability; final choices and evidence are in the results report.')
        text=text.replace('Candidate engineered features, not yet implemented:','Engineered candidates evaluated in the bounded experiments:')
        text=text.replace('These are planned capabilities, not implemented model features.','These sections are implemented; conditional and synthetic adaptations are identified in the completion index.')
        text=text.replace('جميع التجارب **مخططة ولم تنفذ بعد**.','تم تنفيذ التجارب أو تكييفها بوضوح كما يبيّن فهرس الإنجاز؛ النطاق الفعلي والعينات موثقة هناك.')
        text=text.replace('is a planned experimental curriculum, not completed work and not a requirement to combine incompatible transformations into one pipeline.','records the approved experimental curriculum; actual completed/adapted work is indexed separately and does not require combining incompatible transformations into one pipeline.')
        text=text.replace('No model or performance table is currently trained/populated.','Models and performance tables are now populated; consult reports/FINAL_RESULTS.md.')
        write(file,text)
    evaluation_doc=(ROOT/'docs/EVALUATION.md').read_text(encoding='utf8').replace('No preprocessing is fitted yet.','Preprocessing has now been fitted inside the recorded grouped searches; final models and checksums are saved.')
    write('docs/EVALUATION.md',evaluation_doc+'\n## Execution record\n\nThe frozen-before-test decision is committed in '+freeze_commit+'. One-time final test results are in reports/final_evaluation.json. Full-data SVM uses LinearSVC or Nystroem+LinearSVC after bounded exact-kernel exploration; this budget choice was made before test access. No test-driven retuning followed.\n')
    write('models/README.md','# Fitted pipelines\n\nThe three official fitted pipelines and JSON metadata are tracked in this private repository. Load only trusted joblib artifacts. File SHA-256 values and validation thresholds are recorded in reports/frozen_finalists.json. SVM uses an approximate RBF mapping, not exact kernel SVC. Models require the complete precomputed source-feature schema. No refit on validation after threshold selection.\n')
    write('reports/README.md','# Completed experiment artifacts\n\nStart with FINAL_RESULTS.md or project_report.html. tables/ contains real recorded training-only experiments, full-training searches and the final once-only test evaluation. figures/ contains exported plots. frozen_finalists.json was committed before final_evaluation.json. Model-specific tables label sample sizes and scope. Failed historical attempts in shared_experiments.csv were repaired; use the last record per experiment/variant/family (all latest records completed). Never interpret synthetic demonstration scores as phishing performance.\n')
    write('notebooks/README.md','# Executed project notebooks\n\nStart with **Phishing_Classification_Project.ipynb**, the combined notebook containing all executed chapters. Individual chapters 00–09 are also provided for easier navigation, alongside the earlier synthetic environment check.\n\nEach chapter follows objectives → explanation → code → result table/plot → interpretation/questions. Expensive searches are reproduced by scripts; notebooks read their saved artifacts to avoid silently retraining thousands of models on Run All. The final comparison reads saved test results only. Saved official pipelines enable the prediction chapter. See docs/SETUP.md for running and reproduction.\n')
    setup=(ROOT/'docs/SETUP.md').read_text(encoding='utf8')
    setup_extra='''
## الدفاتر المكتملة

افتح notebooks/Phishing_Classification_Project.ipynb للنسخة المجمعة، أو ملفات 00–09 لكل مرحلة. النتائج والرسومات محفوظة داخل الدفاتر. النماذج الثلاثة محفوظة داخل models/؛ يمكن تشغيل التوقع دون إعادة التدريب.

## إعادة التجارب المكلفة

```powershell
.venv/Scripts/python.exe scripts/run-experiments.py shared
.venv/Scripts/python.exe scripts/run-experiments.py wrappers
.venv/Scripts/python.exe scripts/run-experiments.py diagnostics
.venv/Scripts/python.exe scripts/model-lab-details.py
.venv/Scripts/python.exe scripts/extra-checks.py
.venv/Scripts/python.exe scripts/train-finalists.py
.venv/Scripts/python.exe scripts/evaluate-frozen.py
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe scripts/build-notebooks.py
```

تعتمد بعض السكربتات على نتائج سابقة للتكملة دون إعادتها. السكربت النهائي لا يكرر الاختبار إن كانت نتائجه موجودة. لإجراء دراسة جديدة، استخدم نسخة تجارب منفصلة مع بروتوكول جديد؛ لا تحذف النتائج لإعادة اختيار نموذج على الاختبار نفسه.

تجارب kernels الدقيقة وWrappers مقيدة بعينات تدريب موثقة. المقارنة الرسمية الكاملة تستخدم 8 إعدادات لكل نموذج و5 طيات على كل التدريب. ملف scripts/predict.py يستقبل CSV بخصائص مستخرجة مسبقًا، وليس رابط موقع فقط.
'''
    if '## الدفاتر المكتملة' not in setup:setup+=setup_extra
    write('docs/SETUP.md',setup)
    source=(ROOT/'docs/DATA_SOURCE.md').read_text(encoding='utf8').replace('No model trained. No accuracy claims.','Models are trained and evaluated; see reports/FINAL_RESULTS.md for measured results and limits.')
    write('docs/DATA_SOURCE.md',source)
    config=json.loads((ROOT/'config/experiment.json').read_text(encoding='utf8'));config.update(status='completed_and_evaluated_once',selected_winner=frozen['winner'],final_svm='Nystroem RBF approximation + LinearSVC',final_candidates_per_family=8,exploration_training_rows=1600,final_test_rows=11728)
    write('config/experiment.json',json.dumps(config,indent=2)+'\n')
    common={
        'C01':'reports/tables/shared_experiments.csv','C02':'notebooks/01_eda_and_quality.ipynb',
        **{f'C{i:02d}':'reports/tables/shared_experiments.csv' for i in list(range(3,16))+list(range(18,20))+list(range(21,25))+[27,29,30,31]},
        'C16':'reports/tables/svm_thresholds.csv','C17':'reports/tables/svm_thresholds.csv','C20':'reports/tables/vif.csv',
        'C25':'reports/tables/wrapper_0.csv','C26':'reports/tables/wrapper_0.csv','C28':'reports/tables/wrapper_0.csv',
        'C32':'reports/tables/selection_stability_0.csv','C33':'reports/tables/permutation_importance.csv','C34':'reports/tables/development_comparison.csv',
        'C35':'reports/tables/curves.csv','C36':'reports/tables/curves.csv','C37':'reports/tables/nested_cv.csv','C38':'reports/tables/calibration_comparison.csv',
        'C39':'reports/tables/stability_0.csv','C40':'reports/tables/runtime_sizes.csv','C41':'reports/tables/prediction_examples.csv','C42':'notebooks/08_prediction_and_export.ipynb'}
    evidence={**common,**{f'L{i:02d}':'reports/tables/logistic_extensions.csv' for i in range(1,12)},**{f'S{i:02d}':'reports/tables/svm_extensions.csv' for i in range(1,15)},**{f'T{i:02d}':'reports/tables/tree_extensions.csv' for i in range(1,17)}}
    evidence.update(L01='reports/tables/sigmoid_check.csv',L05='reports/tables/sgd_curves.csv',L06='reports/tables/logistic_coefficients.csv',L07='reports/tables/logistic_inference.csv',L08='reports/tables/logistic_bootstrap_coefficients.csv',L11='notebooks/09_extended_demonstrations.ipynb',
                    S05='notebooks/05_svm.ipynb',S06='notebooks/09_extended_demonstrations.ipynb',S07='notebooks/05_svm.ipynb',S12='notebooks/09_extended_demonstrations.ipynb',S13='reports/tables/svm_compact_subset.csv',S14='reports/svm_determinism.json',
                    T01='reports/tables/tree_stumps.csv',T08='reports/tree_rules.txt',T09='reports/tables/tree_decision_paths.csv',T10='reports/tables/tree_impurity_importance.csv',T11='reports/tree_scaling_check.json',T13='reports/tables/tree_bootstrap_structure.csv',T14='notebooks/09_extended_demonstrations.ipynb',T15='reports/tables/shared_experiments.csv')
    rows=[]
    for identifier,path in sorted(evidence.items()):
        assert (ROOT/path).exists(),path
        scope='bounded training-only model experiment'
        if identifier in ['C02','C20']:scope='shared training-only diagnostic; not repeated unnecessarily'
        if identifier in ['C16','C17']:scope='threshold selected on full validation; no test tuning'
        if identifier in ['C25','C26','C28']:scope='~600 training rows; grouped internal search; best scores exploratory'
        if identifier=='C34':scope='8 candidates x 5 folds per family on all 35,187 training rows'
        if identifier=='C37':scope='~1,600 training rows; 3 outer x 3 inner grouped folds'
        if identifier in ['L11','S05','S06','S07','S12','T14']:scope='synthetic teaching illustration, not official performance'
        if identifier=='T15':scope='real ASN ordinal/one-hot comparison for all families; synthetic category illustration'
        if identifier in ['C41','C42']:scope='frozen predictions / save-load verification; no retuning'
        if identifier=='T16':scope='auxiliary ensemble comparison; not a fourth official finalist'
        rows.append(dict(experiment_id=identifier,status='completed_or_explicitly_adapted',scope=scope,evidence=path))
    pd.DataFrame(rows).to_csv(ROOT/'reports/tables/experiment_coverage.csv',index=False)
    md='# Experiment completion index\n\nAll 83 planned identifiers are mapped below. “Completed or explicitly adapted” does not mean every method was stacked into the winner. Diagnostics, bounded searches and synthetic teaching demonstrations retain separate scopes. Main classifiers remain the approved three.\n\n'
    md+='| ID | Actual scope | Evidence |\n|---|---|---|\n'
    for row in rows:md+=f"| {row['experiment_id']} | {row['scope']} | [{row['evidence']}](../{row['evidence']}) |\n"
    md+='\n## Adaptations\n\nRaw-category encoding is applied only to the opaque ASN feature or synthetic examples, not all numeric counts. Rebalancing is optional on already near-balanced data; the deliberately skewed sample is teaching-only. Grouped RFE-count search replaces plain RFECV internal folds to keep groups and preprocessing boundaries explicit. Wrappers use eight predeclared features; exhaustive search uses six (63 subsets) rather than an unbounded search. PCA is a separate compression experiment; final SVM uses a 300-component kernel approximation (not PCA). Exact SVC kernels are evaluated on bounded samples; the full-data grid uses scalable linear/approximate SVM. Regression and multiclass examples are synthetic appendices only. No live URL collector or unseen research-report template is claimed complete.\n'
    write('docs/EXPERIMENT_COVERAGE.md',md)
    print('Updated result-aware documentation and',len(rows),'experiment mappings.')


if __name__=='__main__':main()
