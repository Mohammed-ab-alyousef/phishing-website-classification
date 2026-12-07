"""Lab classifier coverage, with grouped train-only CV and validation diagnostics.

The historical final test is deliberately not loaded by this module.
"""
from pathlib import Path
import hashlib
import json
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Perceptron, SGDClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.kernel_approximation import Nystroem
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier, GradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (average_precision_score, roc_auc_score, accuracy_score,
    balanced_accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)
from threadpoolctl import threadpool_limits
from src.project import SentinelFeatures, FrameImputer

SEED = 42
# Every entry is declared before execution; parameters are not chosen on validation.
SPECS = [
    ('dummy', 'Dummy majority baseline', 'Baseline', '2:101', False, "DummyClassifier(strategy='most_frequent')"),
    ('logistic', 'Logistic Regression', 'Logistic Regression', '2:117;3:28;6:70', True, "LogisticRegression(C=.1, solver='liblinear', max_iter=5000, random_state=42)"),
    ('tree', 'Decision Tree', 'Decision Tree', '7:41,46,50', False, "DecisionTreeClassifier(min_samples_leaf=20, random_state=42)"),
    ('svm_rbf_approx', 'SVM RBF approximation', 'SVM', '5:24 (scalable adaptation)', True, "Pipeline([('rbf', Nystroem(gamma=.01, n_components=300, random_state=42)), ('svm', LinearSVC(C=10, max_iter=20000, random_state=42))])"),
    ('linear_svm', 'LinearSVC', 'SVM', '5:24,40', True, "LinearSVC(C=1, max_iter=20000, random_state=42)"),
    ('knn', 'K Nearest Neighbours', 'KNN', '2:86;3:26;5:73;6:85;7:67', True, "KNeighborsClassifier(n_neighbors=15, weights='distance', n_jobs=2)"),
    ('naive_bayes', 'Gaussian Naive Bayes', 'Naive Bayes', '5:73;7:67', True, "GaussianNB(var_smoothing=1e-9)"),
    ('perceptron', 'Perceptron', 'Perceptron', '5:13', True, "Perceptron(max_iter=5000, tol=1e-3, random_state=42)"),
    ('sgd_hinge', 'SGD hinge', 'SGDClassifier', '5:24', True, "SGDClassifier(loss='hinge', alpha=1e-4, max_iter=5000, tol=1e-4, random_state=42)"),
    ('sgd_log', 'SGD logistic', 'SGDClassifier', '6:83', True, "SGDClassifier(loss='log_loss', alpha=1e-4, max_iter=5000, tol=1e-4, random_state=42)"),
    ('mlp', 'Neural Network MLP', 'MLP', '5:73', True, "MLPClassifier(hidden_layer_sizes=(32,), alpha=1., max_iter=400, tol=1e-3, early_stopping=False, random_state=42)"),
    ('forest', 'Random Forest', 'Random Forest', '3:86;5:73;6:85;7:67,71', False, "RandomForestClassifier(n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=2)"),
    ('bagging', 'Bagging Trees', 'Bagging', '7:67', False, "BaggingClassifier(estimator=DecisionTreeClassifier(min_samples_leaf=5), n_estimators=50, random_state=42, n_jobs=2)"),
    ('boosting', 'Gradient Boosting', 'Gradient Boosting', '7:67', False, "GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)"),
]
BOUNDED_SPECS = [
    ('ref_logistic', 'Logistic reference', 'Logistic Regression', '6:70', True, "LogisticRegression(C=.1, solver='liblinear', max_iter=5000, random_state=42)"),
    ('ref_approx', 'Approximate SVM reference', 'SVM', '5:24 adaptation', True, "Pipeline([('rbf', Nystroem(gamma=.01, n_components=300, random_state=42)), ('svm', LinearSVC(C=10, max_iter=20000, random_state=42))])"),
    *[(f'svc_{kernel}_{degree}', f'Exact SVC {kernel}' + (f' degree {degree}' if kernel=='poly' else ''), 'SVM', '5:33,42', True,
       f"SVC(kernel='{kernel}', degree={degree}, coef0={1 if kernel=='poly' else 0}, C=1, gamma='scale', max_iter=50000)")
      for kernel,degree in [('linear',3),('rbf',3),('poly',2),('poly',3),('sigmoid',3)]],
    ('ovr', 'One versus Rest SVC', 'SVM wrapper', '5:65', True, "SVC(kernel='rbf', C=1, max_iter=50000)"),
    ('ovo', 'One versus One SVC', 'SVM wrapper', '5:65', True, "SVC(kernel='rbf', C=1, max_iter=50000)"),
    ('cal_svc', 'Sigmoid calibrated SVC', 'Calibration', '5:58', True, "SVC(kernel='rbf', C=1, max_iter=50000)"),
    ('cal_linear', 'Isotonic calibrated LinearSVC', 'Calibration', '5:58', True, "LinearSVC(C=1, max_iter=20000, random_state=42)"),
    ('svc_probability', 'SVC built in probability', 'SVM', '5:58', True, "SVC(kernel='rbf', C=1, probability=True, random_state=42, max_iter=50000)"),
]

def build_estimator(spec, X, y, groups):
    key, name, family, lab, scaled, constructor = spec
    # Constructors above are local project code, never user-supplied input.
    estimator = eval(constructor, globals())
    base = Pipeline([('semantic', SentinelFeatures()), ('impute', FrameImputer()),
                     ('scale', StandardScaler() if scaled else 'passthrough'), ('model', estimator)])
    if key == 'ovr': return OneVsRestClassifier(base)
    if key == 'ovo':
        # OvO internally converts to ndarray. Prepare within the OUTER training
        # fold, then wrap the classifier; no inner holdout is used by OvO.
        return Pipeline(base.steps[:-1]+[('model',OneVsOneClassifier(estimator))])
    if key.startswith('cal_'):
        inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=42).split(X,y,groups))
        # The WHOLE preparation pipeline is refit inside each calibration fold.
        return CalibratedClassifierCV(base, method='isotonic' if key=='cal_linear' else 'sigmoid', cv=inner)
    return base

def model_scores(model, X):
    if hasattr(model, 'predict_proba'): return model.predict_proba(X)[:, 1]
    return model.decision_function(X)

def classification_metrics(y, predicted, score):
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0,1]).ravel()
    return dict(accuracy=float(accuracy_score(y,predicted)),
        balanced_accuracy=float(balanced_accuracy_score(y,predicted)),
        precision=float(precision_score(y,predicted,zero_division=0)),
        recall=float(recall_score(y,predicted,zero_division=0)),
        specificity=float(recall_score(y,predicted,pos_label=0,zero_division=0)),
        f1=float(f1_score(y,predicted,zero_division=0)),
        average_precision=float(average_precision_score(y,score)),
        roc_auc=float(roc_auc_score(y,score)),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def evaluate_spec(spec, X, y, groups, V, vy, *, output, scope, resume=True):
    output = Path(output); output.mkdir(parents=True,exist_ok=True)
    path = output / (spec[0]+'.json')
    signature = hashlib.sha256((repr(spec)+scope+str(len(X))+str(len(V))).encode()).hexdigest()
    if resume and path.exists():
        result=json.loads(path.read_text(encoding='utf-8'))
        if result['signature'] != signature: raise ValueError('Cached configuration changed')
        return result
    folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(X,y,groups))
    cv=[]; caught_messages=[]; converged=True; begin=time.perf_counter()
    for fold,(tr,va) in enumerate(folds):
        assert not set(groups[tr]) & set(groups[va])
        with threadpool_limits(limits=2), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model=build_estimator(spec,X.iloc[tr],y.iloc[tr],groups[tr]).fit(X.iloc[tr],y.iloc[tr])
            score=model_scores(model,X.iloc[va]); predicted=model.predict(X.iloc[va])
        caught_messages.extend(str(w.message) for w in caught)
        converged &= not any(issubclass(w.category,ConvergenceWarning) for w in caught)
        cv.append(dict(fold=fold,**classification_metrics(y.iloc[va],predicted,score)))
        print(f'{spec[1]} | fold {fold+1}/3 | AP {cv[-1]["average_precision"]:.4f}',flush=True)
    # Selection evidence is recorded before evaluating the existing validation set.
    selection=dict(cv_average_precision=float(np.mean([r['average_precision'] for r in cv])),
                   cv_ap_sd=float(np.std([r['average_precision'] for r in cv],ddof=1)))
    with threadpool_limits(limits=2), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fitted=build_estimator(spec,X,y,groups).fit(X,y)
        score=model_scores(fitted,V); predicted=fitted.predict(V)
    caught_messages.extend(str(w.message) for w in caught)
    converged &= not any(issubclass(w.category,ConvergenceWarning) for w in caught)
    result=dict(key=spec[0],model=spec[1],family=spec[2],lab_cells=spec[3],scope=scope,
        signature=signature,training_rows=len(X),validation_rows=len(V),folds=3,
        constructor=spec[-1],scaled=spec[4],cv= cv,**selection,
        validation=classification_metrics(vy,predicted,score),
        score_type='probability_estimate' if hasattr(fitted,'predict_proba') else 'decision_score',
        threshold_policy='estimator default, fixed before evaluation; no validation tuning',
        convergence_ok=bool(converged),warning_examples=list(dict.fromkeys(caught_messages))[:12],
        seconds=time.perf_counter()-begin,
        limitations=['Development comparison: validation has been used in prior project work; not a fresh final-test claim']+
            (['Built-in SVC probability calibration uses internal non-grouped folds; teaching-only'] if spec[0]=='svc_probability' else []))
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    pd.DataFrame(dict(actual=vy.to_numpy(),score=score,predicted=predicted)).to_csv(output/(spec[0]+'_validation_predictions.csv'),index=False)
    return result

def comparison_frame(results):
    return pd.DataFrame([dict(model=r['model'],family=r['family'],scope=r['scope'],
        train_rows=r['training_rows'],cv_AP=r['cv_average_precision'],cv_AP_sd=r['cv_ap_sd'],
        convergence_ok=r['convergence_ok'],seconds=r['seconds'],
        **{'validation_'+k:v for k,v in r['validation'].items()}) for r in results])
