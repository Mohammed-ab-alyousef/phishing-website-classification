"""Complete bounded exhaustive search and additional interpretation demonstrations."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import itertools
import json
import time
import numpy as np
import pandas as pd
from sklearn import set_config
from sklearn.inspection import permutation_importance
from src.project import *

set_config(transform_output='pandas')


def main():
    X,y,g=load_partition('train');X,y,g=grouped_sample(X,y,g,300,seed=82)
    candidates=WRAPPER_COLUMNS[:6]
    rows=[]
    for family in FAMILIES:
        for k in range(1,len(candidates)+1):
            for subset in itertools.combinations(candidates,k):
                result=cv_result(make_pipeline(family),X[list(subset)],y,g,folds=3)
                rows.append(dict(family=family,features='|'.join(subset),n_features=k,average_precision=result['average_precision'],elapsed_seconds=result['elapsed_seconds'],n_rows=len(X),folds=3,scope='bounded_exhaustive_search_optimistic_best_score'))
        print('Exhaustive 63 subsets complete:',family,flush=True)
    pd.DataFrame(rows).to_csv(TABLES/'exhaustive_search.csv',index=False)
    X,y,g=load_partition('train');X,y,g=grouped_sample(X,y,g,1600)
    tr,va=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X,y,g))[0]
    m=make_pipeline('Decision Tree').fit(X.iloc[tr],y.iloc[tr])
    names=m[:-1].get_feature_names_out();values=m.named_steps['model'].feature_importances_
    pd.DataFrame({'feature':names,'impurity_importance':values}).to_csv(TABLES/'tree_impurity_importance.csv',index=False)
    rng=np.random.default_rng(42);unique=np.unique(g[tr]);records=[];votes=[]
    from sklearn.tree import DecisionTreeClassifier
    for b in range(30):
        keys=rng.choice(unique,len(unique),replace=True);idx=np.concatenate([tr[g[tr]==key] for key in keys])
        tree=make_pipeline('Decision Tree',model=DecisionTreeClassifier(random_state=b)).fit(X.iloc[idx],y.iloc[idx])
        names=tree[:-1].get_feature_names_out();t=tree.named_steps['model'];vote=tree.predict(X.iloc[va]);votes.append(vote)
        records.append(dict(bootstrap=b,root_feature=str(names[t.tree_.feature[0]]),depth=t.get_depth(),leaves=t.get_n_leaves(),holdout_accuracy=float(np.mean(vote==y.iloc[va].to_numpy()))))
    pd.DataFrame(records).to_csv(TABLES/'tree_bootstrap_structure.csv',index=False)
    vote_share=np.asarray(votes).mean(axis=0)
    dump_json(ROOT/'reports/tree_instability.json',dict(bootstrap_trees=30,distinct_roots=len(set(r['root_feature'] for r in records)),holdout_majority_agreement_mean=float(np.maximum(vote_share,1-vote_share).mean()),scope='bounded training group holdout'))
    # Attribute-level one-hot vs ordinal comparison already exists on real ASN data.
    # Verify the 90% recall threshold is selected on validation by the finalist script.
    s=pd.read_csv(TABLES/'svm_extensions.csv')
    base=float(s.loc[s.variant.eq('LinearSVC'),'roc_auc'].iloc[0])
    curve=s[s.experiment_id.eq('S13')].copy();curve['k']=curve.variant.str.extract(r'(\d+)$').astype(int)
    curve['within_001_of_all_feature_baseline']=curve.roc_auc.ge(base-.01)
    curve.to_csv(TABLES/'svm_compact_subset.csv',index=False)
    dump_json(ROOT/'reports/extra_checks_status.json',dict(status='completed',exhaustive_subsets=63,per_model_folds=3,exhaustive_rows=300,tree_bootstraps=30,test_seen=False))


if __name__=='__main__':main()
