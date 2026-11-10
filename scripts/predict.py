"""Predict a CSV of precomputed features using a frozen classifier; no training."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import joblib
import numpy as np
import pandas as pd
from sklearn import set_config
from src.project import ROOT,scores
set_config(transform_output='pandas')


def predict(frame,family=None):
    frozen=json.loads((ROOT/'reports/frozen_finalists.json').read_text(encoding='utf8'))
    family=frozen['winner'] if family is None else family
    info=next(item for item in frozen['models'] if item['summary']['family']==family)
    expected=info['raw_input_features']
    if set(expected)-set(frame):raise ValueError(f'Missing features: {sorted(set(expected)-set(frame))}')
    X=frame[expected].apply(pd.to_numeric,errors='raise')
    if not np.isfinite(X.to_numpy()).all():raise ValueError('Inputs must be finite precomputed numeric features; use documented -1 sentinels where appropriate.')
    model=joblib.load(ROOT/info['model_file']);score=scores(model,X);pred=(score>=info['threshold']).astype(int)
    result=pd.DataFrame({'predicted_phishing':pred,'label':np.where(pred==1,'phishing','legitimate'),'score':score},index=X.index)
    result['score_type']=info['score_type'];result['threshold']=info['threshold'];result['model']=family
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_csv');parser.add_argument('output_csv');args=parser.parse_args()
    predict(pd.read_csv(args.input_csv)).to_csv(args.output_csv,index=False)
    print('Predictions saved:',args.output_csv)


if __name__=='__main__':main()
