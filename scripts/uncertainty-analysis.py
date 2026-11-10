"""Group-bootstrap uncertainty of fixed predictions; no model fitting or new test scoring."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score,average_precision_score
from src.project import ROOT,TABLES,FAMILIES,dump_json,load_partition


def main():
    mapping=pd.read_csv(ROOT/'data/splits/row-mapping.csv')
    groups=mapping.loc[mapping['split'].eq('test'),'group_id'].to_numpy()
    keys=np.unique(groups);members={k:np.flatnonzero(groups==k) for k in keys}
    predictions={f:pd.read_csv(TABLES/f"{f.lower().replace(' ','_')}_test_predictions.csv") for f in FAMILIES}
    rng=np.random.default_rng(20261110);records=[];differences=[]
    for b in range(400):
        idx=np.concatenate([members[key] for key in rng.choice(keys,size=len(keys),replace=True)])
        draw={}
        for family,p in predictions.items():
            actual=p.actual.to_numpy()[idx];pred=p.predicted.to_numpy()[idx];score=p.score.to_numpy()[idx]
            values={'accuracy':accuracy_score(actual,pred),'f1':f1_score(actual,pred),'average_precision':average_precision_score(actual,score)}
            draw[family]=values
            records.extend(dict(draw=b,family=family,metric=k,value=float(v)) for k,v in values.items())
        for metric in ['accuracy','f1','average_precision']:
            differences.append(dict(draw=b,metric=metric,tree_minus_svm=draw['Decision Tree'][metric]-draw['SVM'][metric]))
    draws=pd.DataFrame(records);rows=[]
    full=pd.read_csv(TABLES/'final_test_comparison.csv').set_index('family')
    for (family,metric),part in draws.groupby(['family','metric']):
        low,high=np.quantile(part.value,[.025,.975])
        rows.append(dict(family=family,metric=metric,estimate=full.loc[family,metric],ci_low=low,ci_high=high,bootstrap_draws=400,method='percentile predictor-group bootstrap of fixed held-out predictions'))
    pd.DataFrame(rows).to_csv(TABLES/'confidence_intervals.csv',index=False)
    diffs=pd.DataFrame(differences)
    pd.DataFrame([dict(metric=k,estimate=full.loc['Decision Tree',k]-full.loc['SVM',k],ci_low=part.tree_minus_svm.quantile(.025),ci_high=part.tree_minus_svm.quantile(.975),comparison='Decision Tree minus SVM') for k,part in diffs.groupby('metric')]).to_csv(TABLES/'paired_model_differences.csv',index=False)
    # Build display/validation ranges from TRAINING only, not test data.
    X,_,_=load_partition('train')
    dump_json(ROOT/'config/input_contract.json',dict(source='training only',feature_count=111,features={c:dict(minimum=float(X[c].min()),maximum=float(X[c].max()),sentinel_minus_one=bool(X[c].eq(-1).any())) for c in X}))
    dump_json(ROOT/'reports/uncertainty_analysis.json',dict(bootstrap_draws=400,unit='identical predictor group',new_model_fits=0,new_test_predictions=0,method='percentile intervals on fixed existing predictions',limitations=['conditional on this held-out sample and fixed trained models','not retraining uncertainty','no true domain/time IDs; predictor groups do not represent every real dependency','multiple exploratory comparisons are not confirmatory causal claims']))
    print(pd.DataFrame(rows).round(5).to_string(index=False))


if __name__=='__main__':main()
