"""One-time locked test evaluation of already-frozen models and thresholds."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import hashlib
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn import set_config
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report,confusion_matrix
from src.project import *
set_config(transform_output='pandas')


def main():
    output=ROOT/'reports/final_evaluation.json'
    if output.exists():
        print('Test already evaluated; retaining frozen results. No new evaluation performed.');return
    frozen_path=ROOT/'reports/frozen_finalists.json'
    frozen=json.loads(frozen_path.read_text(encoding='utf8'))
    assert frozen['status']=='frozen_before_test' and frozen['test_seen'] is False
    # Verify every model file before unlocking test data.
    for info in frozen['models']:
        path=ROOT/info['model_file']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==info['model_sha256']
    X,y,g=load_partition('test',allow_test=True)
    _,ty,tg=load_partition('train')
    assert not set(tg)&set(g)
    rows=[];class_rows=[];examples=[];cms={}
    for info in frozen['models']:
        family=info['summary']['family'];model=joblib.load(ROOT/info['model_file']);start=time.perf_counter()
        score=scores(model,X);elapsed=time.perf_counter()-start
        pred=(score>=info['threshold']).astype(int)
        row=dict(family=family,**metrics(y,pred,score,info['score_type']=='probability'),threshold=info['threshold'],prediction_seconds=elapsed,
                 raw_input_features=X.shape[1],transformed_features=len(info['features']),winner_selected_before_test=(family==frozen['winner']))
        rows.append(row)
        report=classification_report(y,pred,output_dict=True,zero_division=0)
        for label in ['0','1']:
            class_rows.append(dict(family=family,label=int(label),meaning='legitimate' if label=='0' else 'phishing',**report[label]))
        cms[family]=confusion_matrix(y,pred).tolist()
        slug=family.lower().replace(' ','_')
        pd.DataFrame({'actual':y,'score':score,'predicted':pred}).to_csv(TABLES/f'{slug}_test_predictions.csv',index=False)
        for kind,mask in [('correct',pred==y.to_numpy()),('error',pred!=y.to_numpy())]:
            for i in np.flatnonzero(mask)[:5]:
                examples.append(dict(family=family,kind=kind,test_row=int(i),actual=int(y.iloc[i]),prediction=int(pred[i]),score=float(score[i]),threshold=info['threshold'],length_url=float(X.iloc[i].length_url),domain_length=float(X.iloc[i].domain_length)))
    majority=int(ty.value_counts().idxmax())
    pd.DataFrame([dict(family='Dummy majority baseline',**metrics(y,np.full(len(y),majority),np.full(len(y),float(ty.mean()))))]).to_csv(TABLES/'dummy_baseline.csv',index=False)
    save=pd.DataFrame(rows);save.to_csv(TABLES/'final_test_comparison.csv',index=False)
    pd.DataFrame(class_rows).to_csv(TABLES/'test_per_class_metrics.csv',index=False)
    pd.DataFrame(examples).to_csv(TABLES/'prediction_examples.csv',index=False)
    dump_json(output,dict(status='evaluated_once_after_freeze',frozen_document_sha256=hashlib.sha256(frozen_path.read_bytes()).hexdigest(),
              winner=frozen['winner'],test_rows=len(X),results=rows,confusion_matrices=cms,
              limitations=['historical benchmark; not live internet prevalence','no raw domain/timestamp IDs for domain/temporal independence','hyperparameter best CV is selection-optimistic; nested pilot reported separately','model requires precomputed 111-feature input','balance does not ensure equal class error rates']))
    print(save[['family','accuracy','precision','recall','specificity','f1','average_precision']].to_string(index=False))
    print('Winner was selected before test:',frozen['winner'])


if __name__=='__main__':main()
