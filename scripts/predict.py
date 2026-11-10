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
from src.inference import predict_frame
set_config(transform_output='pandas')


def predict(frame,family=None):
    return predict_frame(frame,family)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_csv');parser.add_argument('output_csv');args=parser.parse_args()
    predict(pd.read_csv(args.input_csv)).to_csv(args.output_csv,index=False)
    print('Predictions saved:',args.output_csv)


if __name__=='__main__':main()
