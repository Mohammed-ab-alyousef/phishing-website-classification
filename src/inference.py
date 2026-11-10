"""Validated inference shared by CLI, Streamlit, notebooks and the web export."""
from __future__ import annotations
from functools import lru_cache
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from sklearn import set_config
from src.project import ROOT, scores

set_config(transform_output='pandas')
MAX_ROWS=5000


def metadata():
    return json.loads((ROOT/'reports/frozen_finalists.json').read_text(encoding='utf8'))


def input_columns():
    return list(metadata()['models'][0]['raw_input_features'])


def validate_frame(frame, max_rows=MAX_ROWS):
    if not isinstance(frame,pd.DataFrame):
        raise ValueError('المدخل يجب أن يكون جدول بيانات.')
    if frame.empty:
        raise ValueError('الملف لا يحتوي أي سجلات.')
    if len(frame)>max_rows:
        raise ValueError(f'الحد الأقصى {max_rows:,} سجلًا في التجربة الواحدة.')
    if not frame.columns.is_unique:
        raise ValueError('أسماء الأعمدة مكررة؛ استخدم القالب المرفق.')
    expected=input_columns()
    missing=[c for c in expected if c not in frame]
    if missing:
        raise ValueError('أعمدة مطلوبة غير موجودة: '+', '.join(missing[:12])+(' …' if len(missing)>12 else ''))
    try:
        X=pd.DataFrame(frame.loc[:,expected].to_numpy(dtype=float),columns=expected,index=frame.index)
    except (ValueError,TypeError) as exc:
        raise ValueError('كل الخصائص يجب أن تكون أرقامًا. لا تدخل رابطًا أو نصًا داخل خلايا الخصائص.') from exc
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError('توجد خلايا فارغة أو قيم غير منتهية. استخدم قيمًا رقمية و-1 فقط حيث يعني عدم توفر المعلومة وفق وصف العمود.')
    return X


@lru_cache(maxsize=3)
def load_model(family):
    info=next((m for m in metadata()['models'] if m['summary']['family']==family),None)
    if info is None:raise ValueError('اسم النموذج غير معروف.')
    path=ROOT/info['model_file']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=info['model_sha256']:
        raise ValueError('ملف النموذج لا يطابق النسخة المثبتة. أعد تنزيله من المستودع الخاص.')
    return joblib.load(path),info


def predict_frame(frame,family=None):
    family=metadata()['winner'] if family is None else family
    X=validate_frame(frame)
    model,info=load_model(family)
    score=scores(model,X)
    pred=(score>=info['threshold']).astype(int)
    return pd.DataFrame({'predicted_phishing':pred,'label':np.where(pred==1,'phishing','legitimate'),
                         'score':score,'score_type':info['score_type'], 'threshold':info['threshold'],'model':family},index=X.index)


def compare_models(frame):
    X=validate_frame(frame)
    return pd.concat([predict_frame(X,m['summary']['family']).reset_index(names='input_row') for m in metadata()['models']],ignore_index=True)


def sample_data():
    # Public benchmark examples only; never user's uploaded files or test evaluation rows.
    return pd.read_csv(ROOT/'data/preview-10-records.csv')


def distribution_notices(frame):
    """Nonblocking, training-range diagnostics; never clip or invent input values."""
    contract=ROOT/'config/input_contract.json'
    if not contract.exists():return []
    rules=json.loads(contract.read_text(encoding='utf8'))['features']
    warnings=[]
    for col,rule in rules.items():
        values=frame[col]
        if ((values<rule['minimum'])|(values>rule['maximum'])).any():warnings.append(col)
    return warnings
