"""Persist all expanded full-training estimators; use validation only for reload parity."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import sys,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from src.project import load_partition
from src.classification_expansion import SPECS,build_estimator,model_scores

X,y,g=load_partition('train');V,vy,_=load_partition('validation')
out=ROOT/'work/classification_expansion_models';out.mkdir(parents=True,exist_ok=True)
records=[]
for spec in SPECS:
    p=out/(spec[0]+'.joblib')
    with threadpool_limits(limits=2):
        if not p.exists():
            model=build_estimator(spec,X,y,g).fit(X,y);joblib.dump(model,p,compress=3)
        restored=joblib.load(p)
        predicted=model_scores(restored,V.iloc[:30])
    expected=pd.read_csv(ROOT/f'reports/classification_expansion/full_training/{spec[0]}_validation_predictions.csv').score.iloc[:30].to_numpy()
    np.testing.assert_allclose(predicted,expected,rtol=1e-9,atol=1e-10)
    records.append(dict(model=spec[1],path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),reload_parity_rows=30))
    print('Saved and verified:',spec[1],flush=True)
(ROOT/'reports/classification_expansion/exported_models.json').write_text(json.dumps(dict(models=records,training_rows=len(X),test_access=False,note='Weights are local ignored work artifacts; notebook and scripts reproduce them, private GitHub stores code and results.'),indent=2)+'\n')
