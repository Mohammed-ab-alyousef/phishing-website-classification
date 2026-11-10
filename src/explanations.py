"""One-feature replacement sensitivity. No fitted-model changes or causal claims."""
import numpy as np
import pandas as pd
from src.inference import input_columns, sample_data, validate_frame, predict_frame


def explain_record(frame, family=None, reference_index=0):
    X=validate_frame(frame)
    if len(X)!=1:raise ValueError('التفسير يستقبل سجلًا واحدًا؛ اختر سجلًا من الدفعة.')
    features=input_columns()
    reference=sample_data()[features].iloc[reference_index]
    variants=pd.DataFrame(np.repeat(X.to_numpy(),len(features),axis=0),columns=features)
    for i,col in enumerate(features):variants.loc[i,col]=reference[col]
    original=predict_frame(X,family).iloc[0]
    changed=predict_frame(variants,family)
    result=pd.DataFrame({'feature':features,'input_value':X.iloc[0].to_numpy(),
                         'reference_value':reference.to_numpy(),
                         'replacement_score':changed.score.to_numpy(),
                         'score_effect':float(original.score)-changed.score.to_numpy()})
    result['direction']=np.where(result.score_effect>1e-10,'يرفع درجة التصيّد',np.where(result.score_effect<-1e-10,'يخفض درجة التصيّد','دون أثر ملحوظ'))
    return result.sort_values('score_effect',key=abs,ascending=False).reset_index(drop=True)
