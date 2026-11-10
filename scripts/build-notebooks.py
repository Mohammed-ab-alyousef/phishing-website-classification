"""Author and execute lab-style notebooks from reproducible experiment artifacts."""
import json
import sys
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]
M=nbf.v4.new_markdown_cell
C=nbf.v4.new_code_cell
SETUP="""from pathlib import Path
import sys, json, warnings
ROOT = Path.cwd()
if not (ROOT / 'src').exists():
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display, Image, Markdown
from sklearn import set_config
set_config(transform_output='pandas')
from src.project import *
sns.set_theme(style='whitegrid', context='notebook')
pd.set_option('display.max_columns', 15)
pd.set_option('display.max_colwidth', 80)
def table(name):
    return pd.read_csv(TABLES / name)
def plot_save(name):
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=140, bbox_inches='tight')
    plt.show()
print('Repository:', ROOT.name)
"""


def notebook(title,objectives,body):
    return nbf.v4.new_notebook(metadata={'kernelspec':{'display_name':'Phishing Project (Python 3.12)','language':'python','name':'phishing-project'},'language_info':{'name':'python'}},cells=[M(f'# {title}\n\n**Course:** Machine Learning — lab-based classification project\n\n**Dataset:** Kaggle Phishing Websites Dataset (published small variant)\n\n### Learning objectives\n'+objectives+'\n\n> Binary classification: 0 = legitimate; 1 = phishing. Exploratory experiments use training only. No notebook retunes models from the held-out test set.'),C(SETUP)]+body)


def build():
    books={}
    books['00_project_overview']=notebook('Project Overview and Reproducibility','1. Define the task and three classifiers.\n2. Inspect the fixed balanced splits.\n3. Understand evaluation and artifact reuse.',[
        M('## 1. Problem definition\nClassify a website from its **precomputed numeric feature vector**. This project is not a URL crawler. The benchmark balance is 52.26% phishing /47.74% legitimate; it is not a claim about real internet prevalence.'),
        C("manifest=json.loads((ROOT/'data/splits/manifest.json').read_text())\ndisplay(pd.DataFrame(manifest['partitions']).T)\nprint('Original records:',manifest['source_rows'])\nprint('Original class counts:',manifest['class_counts'])\nprint('Exact duplicate rows:',manifest['extra_exact_duplicate_rows'])"),
        M('## 2. Model families and input groups\nCompare Logistic Regression, SVM and Decision Tree. DummyClassifier is a majority baseline. Auxiliary ensembles and synthetic regression/multiclass examples are teaching extensions only.'),
        C("schema=json.loads((ROOT/'config/features.json').read_text())\ndisplay(pd.DataFrame([{'group':k,'count':len(v),'examples':', '.join(v[:4])} for k,v in schema['groups'].items()]))\ndisplay(pd.DataFrame({'model':FAMILIES,'main lab':[6,5,7]}))"),
        M('## 3. Split integrity and reproducibility\nIdentical predictor vectors never cross partitions. All learned preprocessing and selection belong inside training folds; validation chooses thresholds. The final test is read once by the separate frozen evaluator.'),
        C("mapping=pd.read_csv(ROOT/'data/splits/row-mapping.csv')\nassert mapping.source_row_id.is_unique\nassert mapping.groupby('group_id')['split'].nunique().max()==1\nassert len(mapping)==58645\nprint('PASS: unique source rows and disjoint predictor groups')\ndisplay(mapping.groupby(['split','phishing']).size().unstack())"),
        M('## 4. Experimental budgets\nThe broad lab curriculum uses a common approximately 1,600-row grouped training sample and five-fold grouped CV. Wrapper searches use approximately 600 rows and three-fold grouped CV. Nested robustness checks use three outer and three inner folds. Finalist tuning uses **all 35,187 training records**, five grouped folds and eight candidates per family. These scopes must never be mixed when comparing scores.'),
        C("display(pd.Series(json.loads((ROOT/'reports/exploration_sample.json').read_text())))\ndisplay(table('development_comparison.csv')[['family','training_rows','validation_rows','candidates','folds','cv_average_precision']])"),
        M('## 5. Re-running the project\nRun scripts in order: `run-experiments.py shared`, `wrappers`, `diagnostics`; `model-lab-details.py`; `train-finalists.py`; inspect the freeze record, then `evaluate-frozen.py`; `build-notebooks.py`. The last evaluator refuses a second test evaluation. Cached artifacts are displayed by notebooks to avoid silently launching thousands of fits on Run All. The full training and transformation code is in the linked scripts and `src/project.py`.\n\n### Questions\nWhy can a balanced dataset still have unequal class error rates? Why is a duplicate-safe split different from a domain-safe split?'),
    ])
    books['01_eda_and_quality']=notebook('Exploratory Data Analysis and Data Quality','1. Profile features and -1 values.\n2. Inspect class balance, distributions and duplicate structure.\n3. Document quality decisions.',[
        M('## 1. Load training data only\nKeep the raw dataset unchanged. The EDA below uses training records and the already documented split metadata.'),
        C("X,y,g=load_partition('train')\ndisplay(X.head())\ndisplay(X.describe().T.head(15))\nprint('Training shape:',X.shape)\nprint('Blank cells:',X.isna().sum().sum())"),
        M('## 2. Class balance\nThe accepted data range is 40–60% per class. This removes extreme majority dominance but does not certify fairness or model correctness.'),
        C("counts=y.value_counts().sort_index()\nax=counts.rename(index={0:'Legitimate',1:'Phishing'}).plot.bar(color=['teal','coral'],rot=0,figsize=(6,4))\nax.bar_label(ax.containers[0]);plt.ylabel('Training records');plt.title('Training class distribution');plot_save('class_distribution.png')"),
        M('## 3. Completeness and sentinel values\nThere are no blank CSV cells. However, -1 values encode missing/absent information. Structural absence in a URL component is preserved with a flag; unavailable external metrics are represented as missing values and imputed within training folds. These are explicit modeling conventions.'),
        C("profile=table('../column-profile.csv') if False else pd.read_csv(ROOT/'data/column-profile.csv')\ndisplay(profile.sort_values('minus_one_values',ascending=False).head(15))\nminus=X.eq(-1).mean().sort_values(ascending=False).head(15)\nminus.sort_values().plot.barh(figsize=(8,5));plt.xlabel('Share equal to -1');plt.title('Sentinel prevalence in training');plot_save('sentinel_prevalence.png')"),
        M('## 4. Accuracy, consistency and interpretability\nCheck domains and numeric flags before changing values. Large counts are not automatically errors. ASN is an opaque code rather than an ordered measurement; the default final preprocessing excludes its raw numeric code, while encoded versions are tested separately.'),
        C("flags=['domain_in_ip','email_in_url','tls_ssl_certificate','url_shortened']\ndisplay(pd.DataFrame({'feature':flags,'observed_values':[sorted(X[c].unique().tolist()) for c in flags]}))\ndisplay(table('quality_training.csv').head(12))\nprint('Distinct predictor groups:',len(set(g)))"),
        M('## 5. Distributions and possible outliers'),
        C("fig,axes=plt.subplots(1,3,figsize=(15,4))\nfor ax,col in zip(axes,['length_url','domain_length','time_response']):\n    for label,color in [(0,'teal'),(1,'coral')]:\n        values=X.loc[y.eq(label),col];values=values[values>=0]\n        ax.hist(np.log1p(values),bins=35,alpha=.5,density=True,color=color,label=str(label))\n    ax.set_title(col+' (log1p view)');ax.legend(title='Class')\nplot_save('feature_distributions.png')\ndisplay(table('dbscan_review.csv'))"),
        M('## 6. Correlation and quality decisions'),
        C("corr=table('training_correlations.csv').set_index('Unnamed: 0')\ncols=['length_url','domain_length','qty_dot_url','time_response','time_domain_activation','qty_redirects']\ncols=[c for c in cols if c in corr]\nplt.figure(figsize=(7,5));sns.heatmap(corr.loc[cols,cols],annot=True,fmt='.2f',cmap='coolwarm',vmin=-1,vmax=1);plt.title('Training-only correlations');plot_save('correlation_heatmap.png')\ndisplay(table('vif.csv'))"),
        M('### Interpretation and decisions\nRetain raw rows, preserve duplicate groups, interpret sentinels field by field, compare justified treatments, and leave the test set locked. Infinite/high VIF indicates redundancy; it does not prove the corresponding signal is useless. Source collection differences may create shortcuts. Full timestamp/domain identifiers are unavailable, so future-time/domain robustness cannot be established here.\n\n### Lab questions\nWhy is -1 different from a blank? Why should DBSCAN flags be reviewed rather than automatically removed?'),
    ])
    books['02_preprocessing']=notebook('Data Preparation and Model Sensitivity','1. Build fold-safe pipelines.\n2. Compare imputation, scaling, transforms and balancing on all three models.\n3. Explain which operations are demonstrations.',[
        M('## 1. The pipeline\n`raw features → semantic sentinel handling → imputation + indicators → optional numeric transform → scaling → optional selection/resampling → classifier`. For the tree, scaling is normally omitted. The target and split/group identifiers are never inputs.'),
        C("X,y,g=load_partition('train');Xs,ys,gs=grouped_sample(X,y,g,1600)\npipeline=make_pipeline('Logistic Regression')\ndisplay(pipeline)\nsmall=pipeline[:-1].fit_transform(Xs.iloc[:100],ys.iloc[:100])\nprint('Raw inputs:',Xs.shape[1],'transformed inputs in this example:',small.shape[1])\ndisplay(small.head())"),
        M('## 2. Imputation and transformations — identical grouped folds\nCached results below were generated by `scripts/run-experiments.py shared`. Every transformation is refitted inside each fold. Exploratory sample scores are not final test results.'),
        C("experiments=table('shared_experiments.csv');experiments=experiments[experiments.status.eq('completed')].drop_duplicates(['experiment_id','variant','family'],keep='last')\nprep_results=experiments[experiments.experiment_id.isin(['C01','C03','C04','C05','C06','C07','C08','C10','C11','C12'])]\ndisplay(prep_results[['experiment_id','family','variant','average_precision','f1','elapsed_seconds']].round(4))"),
        M('## 3. Scaling sensitivity'),
        C("scaling=experiments[experiments.experiment_id.eq('C09')]\ndisplay(scaling[['family','variant','average_precision','elapsed_seconds']].round(4))\nscaling.pivot(index='family',columns='variant',values='average_precision').plot.bar(figsize=(10,4),rot=0);plt.ylabel('Mean grouped CV average precision');plt.title('Scaling affects model families differently');plot_save('scaling_comparison.png')"),
        M('## 4. Sampling, class weights and the accuracy paradox\nNo resampling is required by the current 52/48 benchmark. We still compare sampling and weights as requested by the labs. A deliberately skewed **training-only** teaching sample illustrates imbalance; validation/test are never resampled. Ordinary SMOTE can create fractional indicator values, so SMOTENC is compared with explicitly marked categorical flags.'),
        C("bal=experiments[experiments.experiment_id.isin(['C13','C14','C15'])]\ndisplay(bal[['family','variant','n_rows','average_precision','precision','recall','f1']].round(4))\nprint('Majority baseline accuracy on full source:',30647/58645)\nprint('A majority-only predictor has zero recall for the other class.')"),
        M('## 5. Feature engineering\nCompare component absence flags, count/length ratios, address-only versus external-only inputs, and ASN encodings. Ratios use a safe nonzero denominator. The final model does not automatically include every engineering experiment.'),
        C("eng=experiments[experiments.experiment_id.eq('C11')]\ndisplay(eng[['family','variant','average_precision','f1']].round(4))\nprint('Best tested preparation variant per family (exploratory):')\ndisplay(prep_results.sort_values('average_precision',ascending=False).groupby('family').head(1)[['family','variant','average_precision']])"),
        M('### Interpretation\nDifferent preprocessing choices produce different tradeoffs. Compare against the same baseline and folds instead of stacking all transformations. A best exploratory score is selection-biased; the final full-training grid and the held-out test serve different roles. Warning counts and messages are retained in the result files.\n\n### Questions\nWhy must imputation happen within each fold? Why are medical-lab resampling ratios not copied unchanged to this balanced dataset?'),
    ])
    books['03_feature_selection']=notebook('Feature Selection and Dimensionality Reduction','1. Compare filters, wrappers, RFE and embedded methods.\n2. Separate PCA from original-feature selection.\n3. Measure stability, runtime and selection bias.',[
        M('## 1. Baseline vs feature selection\nRepeat selectors separately for each of the three classifiers. Univariate filters may miss interactions and may keep redundant features. Model-driven selectors need not agree.'),
        C("df=table('shared_experiments.csv');df=df[df.status.eq('completed')].drop_duplicates(['experiment_id','variant','family'],keep='last')\nsel=df[df.experiment_id.isin(['C18','C19','C21','C22','C23','C24','C27','C29','C30'])]\ndisplay(sel[['experiment_id','family','variant','average_precision','f1','elapsed_seconds']].round(4))"),
        M('## 2. Ranking and number of features\nChi-square uses nonnegative training inputs; RFE uses linear coefficients for linear models and impurity importance for a tree. RBF SVC does not expose a coefficient vector.'),
        C("display(table('anova_ranking.csv').head(15))\npct=sel[sel.experiment_id.eq('C24')].copy();pct['percentile']=pct.variant.str.extract(r'(\\d+)$').astype(int)\nfor family,part in pct.groupby('family'):\n    part=part.sort_values('percentile');plt.plot(part.percentile,part.average_precision,marker='o',label=family)\nplt.xlabel('Percentile retained');plt.ylabel('Grouped CV average precision');plt.legend();plt.title('Feature count is a hyperparameter');plot_save('feature_count_curve.png')"),
        M('## 3. Forward, backward and grouped RFE-CV\nThe bounded search uses eight predeclared features and approximately 600 training rows. Full preprocessing is refitted within each candidate CV fold. These tables are **search scores**, not unbiased outer estimates of the selected subset. Separate nested CV below measures the search optimism.'),
        C("wrappers=pd.concat([table(f'wrapper_{i}.csv') for i in range(3)],ignore_index=True)\ndisplay(wrappers[['family','direction','step','features','search_cv_ap']].round(4))\ndisplay(table('nested_cv.csv').round(4))"),
        M('## 4. PCA: extraction rather than selection'),
        C("pca=table('pca_variance.csv');n95=int(pca.loc[pca.cumulative.ge(.95),'component'].iloc[0])\nprint('Components for 95% variance in this training-only sample:',n95)\nplt.plot(pca.component,pca.cumulative);plt.axhline(.95,color='coral',ls='--');plt.xlabel('Components');plt.ylabel('Cumulative explained variance');plt.title('PCA compression');plot_save('pca_variance.png')"),
        M('## 5. Noise probes and stability'),
        C("display(df[df.experiment_id.eq('C31')][['family','variant','average_precision','f1']].round(4))\nstability=pd.concat([table(f'selection_stability_{i}.csv') for i in range(3)])\nfrequency=stability.groupby(['family','feature']).size().div(20).rename('selection_frequency').reset_index()\ndisplay(frequency.sort_values(['family','selection_frequency'],ascending=[True,False]).groupby('family').head(8))"),
        M('## 6. Permutation importance and correlated twins'),
        C("importance=table('permutation_importance.csv')\nfig,axes=plt.subplots(1,3,figsize=(17,5))\nfor ax,family in zip(axes,FAMILIES):\n    top=importance[importance.family.eq(family)].nlargest(8,'importance').sort_values('importance');ax.barh(top.feature,top.importance);ax.set_title(family);ax.set_xlabel('Decrease in holdout AP')\nplot_save('permutation_importance.png')"),
        M('## 7. Bounded exhaustive subset search\nAll 63 nonempty subsets of six prespecified inputs are evaluated on approximately 300 training rows with three grouped folds, for each family. The maximum search score is selection-optimistic; this is a computational teaching comparison, not an independent final performance estimate.'),
        C("exhaustive=table('exhaustive_search.csv');display(exhaustive.sort_values('average_precision',ascending=False).groupby('family').head(3))"),
        M('### Interpretation\nStability and runtime matter alongside predictive scores. Correlated features can share importance, so a small permutation drop does not prove a feature lacks signal. Wrapper and best-k search scores are optimistic without outer evaluation. PCA sacrifices original-feature interpretability.\n\n### Questions\nWhy can the same selector choose different features for different classifiers? Why is selecting features before CV incorrect?'),
    ])
    for family,slug,number,file in [('Logistic Regression','logistic_regression',4,'logistic_extensions.csv'),('SVM','svm',5,'svm_extensions.csv'),('Decision Tree','decision_tree',6,'tree_extensions.csv')]:
        body=[M('## 1. Build the classifier pipeline\nThis small demonstration is fitted on a bounded training subset only. Full-data tuning results later in this notebook are loaded from the recorded five-fold grouped search.'),
              C(f"X,y,g=load_partition('train');Xs,ys,gs=grouped_sample(X,y,g,1600)\nmodel=make_pipeline({family!r})\nmodel.fit(Xs,ys)\ndisplay(model)\nprint('Training-only demonstration fitted; no test data opened.')"),
              M('## 2. Model-specific experiments\nThese experiments share a duplicate-group-disjoint holdout drawn from the training subset. Their scores are exploratory holdout scores, not CV means or final test scores.'),
              C(f"details=table({file!r})\ndisplay(details[['experiment_id','family','variant','train_average_precision','average_precision','f1','fit_seconds']].round(4))" )]
        if family=='Logistic Regression':
            body += [M('## 3. Sigmoid and odds ratios\nLogistic Regression predicts a class probability despite its name. Coefficients are conditional associations, not causal effects. Standardized coefficients refer to one standard deviation; indicators remain coded as specified by the pipeline.'),
                     C("display(table('sigmoid_check.csv'))\ncoefs=table('logistic_coefficients.csv');display(coefs.reindex(coefs.coefficient.abs().sort_values(ascending=False).index).head(15))\ncoefs.reindex(coefs.coefficient.abs().nlargest(12).index).sort_values('coefficient').plot.barh(x='feature',y='coefficient',legend=False,figsize=(8,5));plt.title('Standardized Logistic Regression coefficients');plot_save('logistic_coefficients.png')"),
                     M('## 4. Statistical inference and coefficient instability\nThe statsmodels analysis uses five prespecified columns on a training subset. The confidence intervals are exploratory and depend on modeling assumptions; do not interpret them as a validated causal analysis.'),
                     C("display(table('logistic_inference.csv').round(5))\nb=table('logistic_bootstrap_coefficients.csv');display(b.groupby('feature').coefficient.agg(['mean','std']).sort_values('std',ascending=False).head(10))"),
                     M('## 5. Gradient descent and scaling'),
                     C("curves=table('sgd_curves.csv');curves=curves[curves.family.eq('Logistic Regression')]\nfor scaled,part in curves.groupby('scaled'):plt.plot(part.epoch,part.log_loss,label=f'scaled={scaled}')\nplt.yscale('log');plt.xlabel('Epoch');plt.ylabel('Holdout log loss');plt.title('SGD logistic convergence');plt.legend();plot_save('logistic_sgd.png')")]
        elif family=='SVM':
            body += [M('## 3. Kernel and regularization tradeoffs\nC controls penalty for violations; gamma controls locality for RBF. A decision-function score is not a probability. Kernel approximation trades exact kernel evaluation for speed.'),
                     C("heat=details[details.experiment_id.eq('S03')].copy()\nheat['C']=heat.variant.str.extract(r'C=([^;]+)').astype(float);heat['gamma']=heat.variant.str.extract(r'gamma=(.+)').astype(float)\nsns.heatmap(heat.pivot(index='C',columns='gamma',values='average_precision'),annot=True,fmt='.3f');plt.title('Bounded training holdout: C vs gamma');plot_save('svm_parameter_heatmap.png')\ndisplay(table('svm_randomized_search.csv')[['params','mean_test_score','std_test_score']])\nprint(json.loads((ROOT/'reports/svm_determinism.json').read_text()))"),
                     M('## 4. Maximum-margin geometry — synthetic illustration'),
                     C("from sklearn.datasets import make_blobs\nfrom sklearn.svm import SVC\nfrom sklearn.inspection import DecisionBoundaryDisplay\nG,gy=make_blobs(n_samples=80,centers=[[-2,-1],[2,1]],cluster_std=.8,random_state=6)\nsv=SVC(kernel='linear',C=100).fit(G,gy)\nfig,ax=plt.subplots(figsize=(7,5))\nDecisionBoundaryDisplay.from_estimator(sv,G,response_method='decision_function',plot_method='contour',levels=[-1,0,1],colors='k',linestyles=['--','-','--'],ax=ax)\nax.scatter(G[:,0],G[:,1],c=gy,cmap='coolwarm');ax.scatter(sv.support_vectors_[:,0],sv.support_vectors_[:,1],s=160,facecolors='none',edgecolors='lime');plt.title('Hyperplane, margins and support vectors');plot_save('svm_geometry.png')\nprint('Support vectors:',sv.n_support_)\nprobe=np.array([[0.,0.],[-3.,-2.],[3.,2.]]);display(pd.DataFrame({'decision':sv.decision_function(probe),'predicted':sv.predict(probe)}))"),
                     M('## 5. Probability calibration\nCalibrate the entire preprocessing+classifier pipeline inside grouped calibration folds. SVC(probability=True) is shown as a separate built-in benchmark; its internal calibration is not guaranteed duplicate-group aware.'),
                     C("display(table('calibration_comparison.csv')[['family','variant','brier','log_loss','average_precision','fit_seconds']].round(4))")]
        else:
            body += [M('## 3. Choosing a root and reading the tree\nA decision stump searches a threshold on one feature. CART uses binary, axis-parallel splits. Gini/entropy are supported; gain ratio and CHAID are conceptual extensions rather than implemented criteria here.'),
                     C("display(table('tree_stumps.csv').sort_values('weighted_gini').head(15))\ndisplay(Image(filename=str(FIGURES/'interpretable_tree.png')))\nprint((ROOT/'reports/tree_rules.txt').read_text())"),
                     M('## 4. Pruning and overfitting\nCompare unrestricted growth, depth/leaf constraints and post-pruning. In the bounded illustration, candidate ccp_alpha values are derived from the training portion only, with an untouched development holdout.'),
                     C("prune=details[details.experiment_id.eq('T06')].sort_values('alpha')\ndisplay(prune[['alpha','depth','leaves','train_average_precision','average_precision','f1']].round(4))\nfig,axes=plt.subplots(1,2,figsize=(11,4));axes[0].plot(prune.alpha,prune.average_precision,marker='o');axes[0].set(xlabel='ccp_alpha',ylabel='Holdout average precision');axes[1].plot(prune.alpha,prune.leaves,marker='o');axes[1].set(xlabel='ccp_alpha',ylabel='Leaves');plot_save('tree_pruning.png')"),
                     M('## 5. Individual paths, scaling and native missing values'),
                     C("display(table('tree_decision_paths.csv'))\nprint('Rescaling agreement:',json.loads((ROOT/'reports/tree_scaling_check.json').read_text()))\ndisplay(details[details.experiment_id.eq('T12')][['variant','average_precision','f1']])\ndisplay(table('tree_bootstrap_structure.csv').groupby('root_feature').size().rename('root_count').sort_values(ascending=False))\ndisplay(table('tree_impurity_importance.csv').sort_values('impurity_importance',ascending=False).head(12))"),
                     M('## 6. Ensemble extension\nRandom Forest and Bagging illustrate how averaging trees changes performance. They do not enter the official three-family finalist ranking.'),
                     C("display(details[details.experiment_id.eq('T16')][['variant','average_precision','f1','fit_seconds']])")]
        body += [M('## Full-training finalist search\nEight candidates × five grouped folds. Each candidate fits its own preprocessing on the training fold. The best CV score is selection-optimistic; the separate nested pilot and untouched final test provide additional context.'),
                 C(f"search=table('{slug}_full_search.csv')\ndisplay(search[['params','mean_train_ap','mean_test_ap','std_test_ap','mean_test_f1','mean_fit_time']].sort_values('mean_test_ap',ascending=False))\ndisplay(table('{slug}_thresholds.csv').round(4))"),
                 M('### Takeaways and questions\nExplain the gap between training and development scores, identify the best tested configuration, discuss runtime/interpretability, and distinguish exploratory subset results from the final full-training comparison. Thresholds were selected from validation, never the final test.')]
        books[f'{number:02d}_{slug}']=notebook(f'{family}: Training, Tuning and Interpretation','1. Apply shared preprocessing and selection.\n2. Run family-specific lab experiments.\n3. Explain predictions and inspect full-training tuning.',body)
    books['07_final_comparison']=notebook('Frozen Finalists and Final Test Evaluation','1. Verify pre-test selection.\n2. Compare three frozen models on the same test records.\n3. Evaluate each class and limitations.',[
        M('## 1. Freeze before test\nThe winner and thresholds were saved before opening test data. This notebook **reads saved evaluation artifacts only**. Re-running it does not reevaluate or retune the models.'),
        C("frozen=json.loads((ROOT/'reports/frozen_finalists.json').read_text());evaluation=json.loads((ROOT/'reports/final_evaluation.json').read_text())\nprint('Winner selected before test:',frozen['winner'])\nprint('Test evaluation status:',evaluation['status'])\ndisplay(table('development_comparison.csv')[['family','cv_average_precision','validation_f1','validation_threshold']].round(4))"),
        M('## 2. Held-out metrics\nAverage precision summarizes the precision–recall curve; it is not identical to trapezoidal PR area. Score rankings use probabilities or signed decision scores as appropriate. The winner is not changed after inspecting this table.'),
        C("final=table('final_test_comparison.csv');display(final.round(5))\ndisplay(table('dummy_baseline.csv').round(4))\nfinal.set_index('family')[['accuracy','balanced_accuracy','precision','recall','specificity','f1']].plot.bar(figsize=(11,5),rot=0);plt.ylim(.5,1);plt.ylabel('Held-out score');plt.title('Frozen three-model comparison');plot_save('final_comparison.png')"),
        M('## 3. Confusion matrices and per-class errors'),
        C("from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay\nfig,axes=plt.subplots(1,3,figsize=(15,4))\nfor ax,family in zip(axes,FAMILIES):\n    ConfusionMatrixDisplay(np.array(evaluation['confusion_matrices'][family]),display_labels=['Legitimate','Phishing']).plot(ax=ax,colorbar=False,cmap='Blues');ax.set_title(family)\nplot_save('confusion_matrices.png')\ndisplay(table('test_per_class_metrics.csv').round(4))"),
        M('## 4. ROC and precision–recall curves'),
        C("fig,axes=plt.subplots(1,2,figsize=(12,5))\nfor family in FAMILIES:\n    slug=family.lower().replace(' ','_');p=table(f'{slug}_test_predictions.csv')\n    RocCurveDisplay.from_predictions(p.actual,p.score,name=family,ax=axes[0]);PrecisionRecallDisplay.from_predictions(p.actual,p.score,name=family,ax=axes[1])\naxes[0].plot([0,1],[0,1],'k--',alpha=.4);plot_save('roc_precision_recall.png')\ndisplay(table('prediction_examples.csv'))"),
        M('## 5. Limits of the conclusion\nResults apply to this historical, near-balanced feature benchmark. Dataset collection sources may introduce artifacts. No full date/domain strings are supplied, so the split cannot establish new-domain or future-time performance. Labels do not imply real-world prevalence. ASN code is omitted from the default numeric pipeline; external lookup availability remains a deployment concern. No causal or live-security guarantee follows from benchmark scores.\n\nThe research-report template is pending; numerical results and methods are prepared for later adaptation.'),
    ])
    books['08_prediction_and_export']=notebook('Save, Load and Predict New Feature Records','1. Load a frozen full pipeline.\n2. Validate a precomputed-feature input.\n3. Export batch predictions without retraining.',[
        M('## 1. Artifact loading\nThe three small official fitted pipelines are versioned in the private repository with metadata and checksums. Reproduce them by running the documented training scripts. Load only trusted model artifacts. Input is the 111-feature schema; this notebook does not crawl a URL.'),
        C("import joblib,hashlib\nfrozen=json.loads((ROOT/'reports/frozen_finalists.json').read_text());winner=frozen['winner'];info=next(m for m in frozen['models'] if m['summary']['family']==winner)\nmodel_path=ROOT/info['model_file'];assert hashlib.sha256(model_path.read_bytes()).hexdigest()==info['model_sha256']\nmodel=joblib.load(model_path)\nprint('Loaded:',winner,'threshold:',info['threshold'])\nprint('Model input columns:',len(info['raw_input_features']))\nprint('Transformed/selected feature count:',len(info['features']))"),
        M('## 2. Batch prediction demonstration\nUse five validation examples as a known-format demonstration. They are not advertised as newly collected websites. The CLI also validates all required features and numeric inputs.'),
        C("import importlib.util\nspec=importlib.util.spec_from_file_location('prediction_cli',ROOT/'scripts/predict.py');prediction_cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(prediction_cli)\nV,vy,vg=load_partition('validation');demo=V.head(5).copy()\nresult=prediction_cli.predict(demo)\ndisplay(result)\nnp.testing.assert_allclose(result.score,scores(model,demo))\nresult.to_csv(ROOT/'reports/tables/batch_prediction_demo.csv',index=False)\nprint('Save/load predictions match.')"),
        M('## 3. Command-line use\n`python scripts/predict.py input_features.csv output_predictions.csv`\n\nKeep feature names, units and meanings consistent with training. Decision scores are not probabilities. Preserve the validation-selected threshold with its exact fitted model. If the model is refitted on additional data, recalibrate and reselect thresholds using an appropriate development protocol.\n\n### Next deliverable\nAdapt the completed methods/results to the professor’s research-report template when supplied.'),
    ])
    books['09_extended_demonstrations']=notebook('Extended Teaching Demonstrations','1. Explain leakage, interactions and kernel geometry.\n2. Demonstrate concepts unsupported by the feature-only dataset.\n3. Keep synthetic tasks separate from the official ranking.',[
        M('## 1. Formatting, decomposition and aggregation\nThe project CSV has no event log or full timestamp. The following tiny simulated log is an isolated teaching example.'),
        C("import sqlite3\nlog=pd.DataFrame({'client':[1,1,2,2], 'timestamp':pd.to_datetime(['2026-01-01 08:00','2026-01-03 10:00','2026-01-02 14:00','2026-01-05 16:00']), 'value':[3,5,2,4]})\nlog['hour']=log.timestamp.dt.hour;log['weekday']=log.timestamp.dt.day_name();display(log)\nsummary=log.groupby('client').agg(events=('value','size'),mean_value=('value','mean'));display(summary)\nwith sqlite3.connect(':memory:') as conn:\n    log.to_sql('events',conn,index=False);display(pd.read_sql('SELECT client, COUNT(*) AS events FROM events GROUP BY client',conn))"),
        M('## 2. Selection leakage on pure noise\nThe wrong procedure selects using all labels before CV. Its score is intentionally invalid and is never used in model comparison.'),
        C("from sklearn.feature_selection import SelectKBest,f_classif\nfrom sklearn.model_selection import cross_val_score,StratifiedKFold\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.pipeline import make_pipeline as skpipe\nfrom sklearn.preprocessing import StandardScaler,PolynomialFeatures\nrng=np.random.default_rng(42);N=rng.normal(size=(160,2000));ny=rng.integers(0,2,160);cv=StratifiedKFold(5,shuffle=True,random_state=42)\nwrong=SelectKBest(f_classif,k=15).fit_transform(N,ny)\na=cross_val_score(LogisticRegression(max_iter=1000),wrong,ny,cv=cv).mean()\nb=cross_val_score(skpipe(SelectKBest(f_classif,k=15),LogisticRegression(max_iter=1000)),N,ny,cv=cv).mean()\ndisplay(pd.DataFrame({'procedure':['INVALID: select outside CV','Valid: selector inside CV'],'accuracy':[a,b]}))"),
        M('## 3. XOR and feature interactions'),
        C("from sklearn.tree import DecisionTreeClassifier\nu=rng.uniform(-1,1,(600,2));uy=(u[:,0]*u[:,1]>0).astype(int)\nF,p=f_classif(u,uy);display(pd.DataFrame({'feature':['x1','x2'],'ANOVA_F':F,'p':p}))\nfor name,m in [('linear logistic',LogisticRegression()),('polynomial logistic',skpipe(PolynomialFeatures(2),StandardScaler(),LogisticRegression(C=10))),('tree',DecisionTreeClassifier(max_depth=5,random_state=42))]:\n    print(name,'CV accuracy:',cross_val_score(m,u,uy,cv=cv).mean())"),
        M('## 4. Support-vector dependence and the kernel trick'),
        C("from sklearn.datasets import make_blobs,make_circles,make_classification\nfrom sklearn.svm import SVC,SVR\nG,gy=make_blobs(n_samples=60,centers=[[-2,-1],[2,1]],cluster_std=.7,random_state=6)\nsv=SVC(kernel='linear',C=100).fit(G,gy);only=SVC(kernel='linear',C=100).fit(G[sv.support_],gy[sv.support_])\nprint('Support-only boundary agreement:',np.mean(sv.predict(G)==only.predict(G)))\nGc,gc=make_circles(n_samples=250,factor=.4,noise=.06,random_state=42)\nfor name,m in [('linear',SVC(kernel='linear')),('explicit square mapping',skpipe(PolynomialFeatures(2),SVC(kernel='linear'))),('implicit polynomial',SVC(kernel='poly',degree=2,coef0=1))]:\n    print(name,'CV accuracy:',cross_val_score(m,Gc,gc,cv=cv).mean())"),
        M('## 5. Dimensions greater than samples; distance concentration'),
        C("HD,hy=make_classification(n_samples=80,n_features=300,n_informative=20,random_state=42)\nfor name,m in [('linear SVM',skpipe(StandardScaler(),SVC(kernel='linear',C=.1))),('overly local RBF',skpipe(StandardScaler(),SVC(gamma=1)))]:\n    print(name,'CV accuracy:',cross_val_score(m,HD,hy,cv=cv).mean())\ncontrast=[]\nfor d in [2,10,100,500]:\n    pts=rng.random((100,d));distance=np.linalg.norm(pts[1:]-pts[0],axis=1);contrast.append({'dimensions':d,'relative_distance_range':(distance.max()-distance.min())/distance.min()})\ndisplay(pd.DataFrame(contrast))"),
        M('## 6. Class-conditional imputation leaks the answer\nFilling by the true class requires a label that is unavailable for a new record. The following table illustrates the dependency and is not a valid preprocessing strategy.'),
        C("toy=pd.DataFrame({'feature':[1.,2.,np.nan,8.,9.,np.nan],'target':[0,0,0,1,1,1]})\ntoy['INVALID_class_fill']=toy.feature.fillna(toy.groupby('target').feature.transform('mean'));display(toy)\nclasses=np.eye(4);display(pd.DataFrame({'wrong_class':[1,2,3],'ordinal_SSE':[1,4,9],'onehot_SSE':[int(((classes[0]-classes[i])**2).sum()) for i in [1,2,3]]}))"),
        M('## 7. Diagonal boundary and categorical encodings'),
        C("from sklearn.inspection import DecisionBoundaryDisplay\nD=rng.uniform(-2,2,(300,2));dy=(D[:,1]>D[:,0]).astype(int)\nfig,axes=plt.subplots(1,2,figsize=(11,4))\nfor ax,m,name in zip(axes,[DecisionTreeClassifier(max_depth=4,random_state=42),LogisticRegression()],['Tree: rectangular regions','Logistic: linear boundary']):\n    m.fit(D,dy);DecisionBoundaryDisplay.from_estimator(m,D,response_method='predict',ax=ax,alpha=.3,cmap='coolwarm');ax.scatter(D[:,0],D[:,1],c=dy,s=8,cmap='coolwarm');ax.set_title(name)\nplot_save('diagonal_boundary_demo.png')\nfrom sklearn.preprocessing import OneHotEncoder,OrdinalEncoder\ncategory=pd.DataFrame({'type':['short','regular','extended','regular']});display(category)\ndisplay(OneHotEncoder(sparse_output=False).fit_transform(category));display(OrdinalEncoder().fit_transform(category))"),
        M('## 8. Multi-class and regression extensions (synthetic only)\nThese small examples cover the other lab tasks without changing our official binary target.'),
        C("from sklearn.multiclass import OneVsRestClassifier,OneVsOneClassifier\nfrom sklearn.linear_model import LinearRegression\nfrom sklearn.tree import DecisionTreeRegressor\nMX,my=make_blobs(n_samples=180,centers=3,random_state=42)\nfor name,m in [('OvO',OneVsOneClassifier(SVC())),('OvR',OneVsRestClassifier(SVC()))]:\n    print(name,'multiclass accuracy:',cross_val_score(m,MX,my,cv=3).mean())\nrx=np.linspace(-2,2,100)[:,None];ry=rx[:,0]**2+rng.normal(0,.1,100)\nfor name,m in [('LinearRegression',LinearRegression()),('SVR',SVR()),('RegressionTree',DecisionTreeRegressor(max_depth=3,random_state=42))]:\n    m.fit(rx,ry);print(name,'example predictions:',m.predict(rx[:3]))"),
        M('### Takeaways\nSynthetic examples illustrate mechanisms; they do not supply additional evidence for the final phishing classifier. Unsupported date/domain/event operations remain clearly separated. Full exhaustive subset search is bounded to a small candidate set and is an optional extension rather than an unbounded 2^111 search.'),
    ])
    return books


def main():
    books=build()
    requested=sys.argv[1:]
    for name,nb in books.items():
        if requested and name not in requested:continue
        output=ROOT/'notebooks'/f'{name}.ipynb'
        nbf.write(nb,output)
        print('Executing',name,flush=True)
        NotebookClient(nb,timeout=300,kernel_name='phishing-project',resources={'metadata':{'path':str(ROOT)}}).execute()
        nbf.validate(nb);nbf.write(nb,output)
        print('PASS',name,'cells=',len(nb.cells),flush=True)
    # Assemble a single reusable report notebook only when every chapter is executed.
    files=[ROOT/'notebooks'/f'{name}.ipynb' for name in books]
    if all(p.exists() and all(c.get('execution_count') is not None for c in nbf.read(p,as_version=4).cells if c.cell_type=='code') for p in files):
        cells=[M('# Phishing Website Classification — Complete Lab Project\n\nThree-model comparison with executed lab-style chapters. Read each chapter’s scope: training-only exploration, full-training tuning, or frozen test evaluation. Model artifacts are reproduced locally; results and code are tracked in the private repository.')]
        for p in files:
            chapter=nbf.read(p,as_version=4)
            cells.extend(chapter.cells)
        complete=nbf.v4.new_notebook(metadata=next(iter(books.values())).metadata,cells=cells)
        nbf.validate(complete)
        nbf.write(complete,ROOT/'notebooks/Phishing_Classification_Project.ipynb')
        print('Complete project notebook assembled:',len(cells),'cells',flush=True)


if __name__=='__main__':main()
