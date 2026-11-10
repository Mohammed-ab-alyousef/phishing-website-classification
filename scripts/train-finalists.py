"""Full-training 5-fold grouped tuning, validation thresholds, then freeze (no test read)."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import hashlib
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn import set_config
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.kernel_approximation import Nystroem
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.svm import LinearSVC, SVC
from src.project import *

set_config(transform_output='pandas')
MODEL_DIR=ROOT/'models';MODEL_DIR.mkdir(exist_ok=True)


def main():
    X,y,g=load_partition('train');V,vy,vg=load_partition('validation')
    assert not set(g)&set(vg)
    folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X,y,g))
    fold_mapping=[]
    for fold,(_,va) in enumerate(folds):
        fold_mapping.extend(dict(training_row=int(i),fold=fold,group_id=g[i]) for i in va)
    pd.DataFrame(fold_mapping).sort_values('training_row').to_csv(TABLES/'final_training_cv_folds.csv',index=False)
    searches={
        'Logistic Regression':{'model__C':[.01,.1,1,10], 'select':['passthrough',SelectKBest(f_classif,k=40)]},
        'SVM':[
            {'model':[LinearSVC(max_iter=10000,random_state=42)],'model__C':[.01,.1,1,10],'kernel_map':['passthrough']},
            {'model':[LinearSVC(max_iter=10000,random_state=42)],'model__C':[1,10],
             'kernel_map':[Nystroem(gamma=.01,random_state=42)],'kernel_map__n_components':[100,300]},
        ],
        'Decision Tree':{'model__max_depth':[5,8,12,None], 'model__min_samples_leaf':[5,20]},
    }
    rows=[];frozen=[]
    for family in FAMILIES:
        slug=family.lower().replace(' ','_');meta_file=MODEL_DIR/f'{slug}.json';model_file=MODEL_DIR/f'{slug}.joblib'
        if meta_file.exists() and model_file.exists():
            info=json.loads(meta_file.read_text());rows.append(info['summary']);frozen.append(info);continue
        pipe=make_pipeline(family)
        pipe.steps.insert(-1,('select','passthrough'))
        if family=='SVM':pipe.steps.insert(-1,('kernel_map','passthrough'))
        grid=GridSearchCV(pipe,searches[family],cv=folds,scoring={'ap':'average_precision','roc_auc':'roc_auc','f1':'f1','balanced_accuracy':'balanced_accuracy'},refit='ap',n_jobs=1,return_train_score=True,error_score='raise',verbose=2)
        start=time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');grid.fit(X,y)
        elapsed=time.perf_counter()-start
        results=pd.DataFrame(grid.cv_results_)
        results.to_csv(TABLES/f'{slug}_full_search.csv',index=False)
        model=grid.best_estimator_;score=scores(model,V)
        thresholds=threshold_choices(vy,score)
        default=.5 if hasattr(model,'predict_proba') else 0.
        t=thresholds['best_f1'];pred=(score>=t).astype(int)
        summary=dict(family=family,cv_average_precision=float(grid.best_score_),cv_roc_auc=float(results.iloc[grid.best_index_].mean_test_roc_auc),
                     validation_threshold=t,recall90_threshold=thresholds['recall_90'],default_threshold=default,
                     validation_f1=float(f1_score(vy,pred)),validation_average_precision=float(average_precision_score(vy,score)),
                     fit_search_seconds=elapsed,candidates=len(results),folds=5,training_rows=len(X),validation_rows=len(V),
                     best_params={k:str(v) for k,v in grid.best_params_.items()},warning_count=len(caught))
        joblib.dump(model,model_file)
        # Verify persistence against the SAME validation scores before freezing.
        np.testing.assert_allclose(scores(joblib.load(model_file),V.iloc[:20]),score[:20])
        names=list(model[:-1].get_feature_names_out())
        info=dict(summary=summary,model_file=str(model_file.relative_to(ROOT)).replace('\\','/'),
                  model_sha256=hashlib.sha256(model_file.read_bytes()).hexdigest(),features=[str(n) for n in names],
                  raw_input_features=list(X.columns),train_hash=json.loads((ROOT/'data/splits/manifest.json').read_text())['split_sha256']['train'],
                  threshold=t,recall90_threshold=thresholds['recall_90'],default_threshold=default,
                  score_type='probability' if hasattr(model,'predict_proba') else 'decision_function',
                  warning_examples=list(dict.fromkeys(str(w.message) for w in caught))[:8])
        dump_json(meta_file,info)
        pd.DataFrame({'actual':vy,'score':score,'predicted':pred,'group_id':vg}).to_csv(TABLES/f'{slug}_validation_predictions.csv',index=False)
        threshold_rows=[]
        for name,threshold in [('default',default),('best_validation_f1',t),('validation_recall90',thresholds['recall_90'])]:
            threshold_rows.append(dict(family=family,setting=name,threshold=threshold,**metrics(vy,(score>=threshold).astype(int),score,hasattr(model,'predict_proba'))))
        pd.DataFrame(threshold_rows).to_csv(TABLES/f'{slug}_thresholds.csv',index=False)
        rows.append(summary);frozen.append(info)
        print(f'FROZEN FAMILY: {family}; CV AP={grid.best_score_:.5f}; validation F1={summary["validation_f1"]:.5f}',flush=True)
    ranking=sorted(rows,key=lambda r:(r['cv_average_precision'],r['validation_f1']),reverse=True)
    dump_json(ROOT/'reports/frozen_finalists.json',dict(status='frozen_before_test',winner=ranking[0]['family'],winner_rule='highest full-training 5-fold group-CV average precision; validation F1 tie-breaker',
              test_seen=False,training_rows=len(X),validation_rows=len(V),models=frozen,ranking=ranking,
              note='Full-data GridSearchCV best scores are selection-optimistic; bounded nested CV is reported separately. No refit on validation after threshold selection.'))
    pd.DataFrame(rows).to_csv(TABLES/'development_comparison.csv',index=False)
    print('WINNER FROZEN BEFORE TEST:',ranking[0]['family'],flush=True)


if __name__=='__main__':main()
