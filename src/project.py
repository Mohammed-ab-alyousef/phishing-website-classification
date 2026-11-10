"""Train-fold-only transformations, grouped evaluation and artifact helpers."""
from __future__ import annotations

import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, log_loss,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, PowerTransformer, RobustScaler, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from imblearn.pipeline import Pipeline as ImbPipeline

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'reports/tables'
FIGURES = ROOT / 'reports/figures'
SEED = 42
FAMILIES = ['Logistic Regression', 'SVM', 'Decision Tree']
WRAPPER_COLUMNS = ['length_url', 'qty_dot_url', 'domain_length', 'time_response',
                   'time_domain_activation', 'qty_redirects', 'tls_ssl_certificate', 'url_shortened']


def dump_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False,
                              default=lambda v: v.item() if isinstance(v, np.generic) else str(v)), encoding='utf-8')


def load_partition(name, *, allow_test=False):
    if name == 'test' and not allow_test:
        raise ValueError('Test is locked: only frozen final evaluation may read it.')
    manifest = json.loads((ROOT/'data/splits/manifest.json').read_text(encoding='utf-8'))
    p = ROOT/f'data/splits/{name}.csv'
    if hashlib.sha256(p.read_bytes()).hexdigest() != manifest['split_sha256'][name]:
        raise ValueError(f'{name}: data hash mismatch')
    data = pd.read_csv(p)
    mapping = pd.read_csv(ROOT/'data/splits/row-mapping.csv')
    mapping = mapping.loc[mapping['split'].eq(name)].reset_index(drop=True)
    assert len(data) == len(mapping)
    np.testing.assert_array_equal(data.phishing, mapping.phishing)
    return data.drop(columns='phishing'), data.phishing, mapping.group_id.to_numpy()


def grouped_sample(X, y, groups, max_rows=1600, seed=42):
    unique = np.unique(groups).copy()
    np.random.default_rng(seed).shuffle(unique)
    selected, n = [], 0
    sizes = pd.Series(groups).value_counts()
    for key in unique:
        selected.append(key)
        n += int(sizes[key])
        if n >= max_rows:
            break
    mask = np.isin(groups, selected)
    return X.loc[mask].reset_index(drop=True), y.loc[mask].reset_index(drop=True), groups[mask]


class SentinelFeatures(TransformerMixin, BaseEstimator):
    """Preserve component absence; impute external unavailable measurements separately.

    Structural -1 means an absent/unavailable URL component: replace with neutral
    zero and explicit presence flag. Lookup -1 becomes NaN, then a fold-fitted
    imputer. These are documented modeling conventions, not recovered truth.
    ASN is an opaque category-like code: omit its numeric value by default.
    """
    def __init__(self, mode='semantic', engineer=False, drop_asn=True):
        self.mode = mode
        self.engineer = engineer
        self.drop_asn = drop_asn

    def fit(self, X, y=None):
        self.feature_names_in_ = np.array(X.columns, dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        self.output_names_ = np.array(self._frame(X).columns, dtype=object)
        return self

    def _frame(self, X):
        out = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.feature_names_in_)
        if self.drop_asn and 'asn_ip' in out:
            out = out.drop(columns='asn_ip')
        if self.mode != 'retain':
            structural = [c for c in out if c.endswith(('_directory', '_file', '_params')) or c in ['directory_length', 'file_length', 'params_length']]
            if self.mode == 'semantic':
                for component, anchor in [('directory', 'directory_length'), ('file','file_length'), ('params','params_length')]:
                    if anchor in out:
                        out[f'{component}_absent'] = out[anchor].eq(-1).astype(float)
                out[structural] = out[structural].replace(-1, 0)
                other = [c for c in out if c not in structural and not c.endswith('_absent')]
                out[other] = out[other].replace(-1, np.nan)
            else:
                out = out.replace(-1, np.nan)
        if self.engineer:
            denom = out.get('length_url', pd.Series(1., index=out.index)).clip(lower=1)
            for col in ['qty_dot_url','qty_hyphen_url','qty_slash_url','directory_length','file_length','params_length']:
                if col in out:
                    out[f'{col}_per_length'] = out[col].clip(lower=0)/denom
            if 'domain_length' in out:
                out['domain_length_fraction'] = out.domain_length.clip(lower=0)/denom
        return out.astype(float)

    def transform(self, X):
        return self._frame(X)

    def get_feature_names_out(self, input_features=None):
        return self.output_names_


class FrameImputer(TransformerMixin, BaseEstimator):
    def __init__(self, strategy='median', indicator=True):
        self.strategy = strategy
        self.indicator = indicator

    def fit(self, X, y=None):
        self.names_ = np.array(X.columns, dtype=object)
        if self.strategy == 'knn':
            self.imputer_ = KNNImputer(n_neighbors=3, add_indicator=self.indicator, keep_empty_features=True)
        else:
            self.imputer_ = SimpleImputer(strategy=self.strategy, fill_value=0,
                                           add_indicator=self.indicator, keep_empty_features=True)
        self.imputer_.fit(X)
        self.output_names_ = self.imputer_.get_feature_names_out(self.names_)
        return self

    def transform(self, X):
        return pd.DataFrame(self.imputer_.transform(X), columns=self.output_names_, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return self.output_names_


class NumericExperiment(TransformerMixin, BaseEstimator):
    def __init__(self, kind='identity', bins=5):
        self.kind = kind
        self.bins = bins

    def fit(self, X, y=None):
        self.columns_ = list(X.columns)
        self.selected_ = [c for c in ['length_url','domain_length','time_response','time_domain_activation'] if c in X]
        self.bounds_ = {}
        for col in self.selected_:
            values = X[col].to_numpy()
            if self.kind == 'clip':
                self.bounds_[col] = np.quantile(values,[.01,.99])
            elif self.kind.startswith(('bins_', 'smooth_')):
                edges = np.unique(np.quantile(values, np.linspace(0,1,self.bins+1))) if self.kind != 'bins_width' else np.linspace(values.min(), values.max(), self.bins+1)
                ids = np.digitize(values, edges[1:-1])
                reps=[]
                for i in range(len(edges)-1):
                    v=values[ids==i]
                    reps.append((v.mean(), np.median(v), v.min(), v.max()) if len(v) else (0.,0.,0.,0.))
                self.bounds_[col]=(edges, np.asarray(reps))
        if self.kind == 'power':
            self.power_columns_=[c for c in self.selected_ if X[c].nunique()>2]
            self.power_=PowerTransformer().fit(X[self.power_columns_])
        return self

    def transform(self, X):
        out=X.copy()
        for col in self.selected_:
            if self.kind == 'clip':
                out[col]=out[col].clip(*self.bounds_[col])
            elif self.kind == 'log':
                out[col]=np.sign(out[col])*np.log1p(np.abs(out[col]))
            elif self.kind.startswith(('bins_', 'smooth_')):
                edges,reps=self.bounds_[col]; ids=np.digitize(out[col],edges[1:-1])
                if self.kind.startswith('bins_'):
                    out[col]=ids.astype(float)
                elif self.kind=='smooth_mean':out[col]=reps[ids,0]
                elif self.kind=='smooth_median':out[col]=reps[ids,1]
                else:
                    lo,hi=reps[ids,2],reps[ids,3]
                    out[col]=np.where(np.abs(out[col]-lo)<=np.abs(out[col]-hi),lo,hi)
        if self.kind=='power':out[self.power_columns_]=self.power_.transform(out[self.power_columns_])
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns_,dtype=object)


class RedundancyFilter(TransformerMixin, BaseEstimator):
    def __init__(self, threshold=.95):self.threshold=threshold
    def fit(self,X,y=None):
        self.names_=np.array(getattr(X,'columns',[f'x{i}' for i in range(np.asarray(X).shape[1])]),dtype=object)
        a=np.asarray(X); keep=np.var(a,axis=0)>1e-10
        with np.errstate(invalid='ignore',divide='ignore'): corr=np.abs(np.corrcoef(a,rowvar=False))
        for j in range(a.shape[1]):
            if keep[j] and any(keep[i] and corr[i,j]>self.threshold for i in range(j)):keep[j]=False
        self.support_=keep;return self
    def transform(self,X):return np.asarray(X)[:,self.support_]
    def get_support(self):return self.support_
    def get_feature_names_out(self,input_features=None):return (self.names_ if input_features is None else np.asarray(input_features))[self.support_]


def classifier(family, **params):
    if family=='Logistic Regression':return LogisticRegression(solver='liblinear', C=1, max_iter=2000, random_state=42, **params)
    if family=='SVM':return LinearSVC(C=.1,max_iter=5000,random_state=42,**params)
    return DecisionTreeClassifier(max_depth=8,min_samples_leaf=10,random_state=42,**params)


def make_pipeline(family, *, model=None, sentinel='semantic', impute='median', scale='default',
                  numeric='identity', engineer=False, drop_asn=True, selector=None, sampler=None):
    if scale=='default':scale='none' if family=='Decision Tree' else 'standard'
    scaler={'none':'passthrough','standard':StandardScaler(),'minmax':MinMaxScaler(), 'robust':RobustScaler()}[scale]
    steps=[('semantic',SentinelFeatures(sentinel, engineer, drop_asn)),
           ('impute',FrameImputer(impute)),('numeric',NumericExperiment(numeric)),('scale',scaler)]
    if selector is not None:steps.append(('select',selector))
    if sampler is not None:steps.append(('resample',sampler))
    steps.append(('model',classifier(family) if model is None else model))
    return ImbPipeline(steps)


def scores(model,X):
    return model.predict_proba(X)[:,1] if hasattr(model,'predict_proba') else model.decision_function(X)


def metrics(y,pred,score,probability=False):
    result={'accuracy':accuracy_score(y,pred),'balanced_accuracy':balanced_accuracy_score(y,pred),
            'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),
            'specificity':recall_score(y,pred,pos_label=0,zero_division=0),'f1':f1_score(y,pred,zero_division=0),
            'f1_macro':f1_score(y,pred,average='macro',zero_division=0),
            'roc_auc':roc_auc_score(y,score),'average_precision':average_precision_score(y,score)}
    if probability:
        result['brier']=brier_score_loss(y,np.clip(score,0,1));result['log_loss']=log_loss(y,np.clip(score,1e-10,1-1e-10))
    return result


def cv_result(pipe,X,y,groups,folds=5):
    rows=[];warning_messages=[];start=time.perf_counter()
    for fold,(tr,va) in enumerate(StratifiedGroupKFold(folds,shuffle=True,random_state=42).split(X,y,groups)):
        assert not set(groups[tr]) & set(groups[va])
        fitted=clone(pipe)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fitted.fit(X.iloc[tr],y.iloc[tr])
        warning_messages += [str(w.message) for w in caught]
        score=scores(fitted,X.iloc[va]); pred=fitted.predict(X.iloc[va])
        result=metrics(y.iloc[va],pred,score)
        result['train_average_precision']=average_precision_score(y.iloc[tr],scores(fitted,X.iloc[tr]))
        rows.append(result)
    result={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    result.update(ap_std=float(np.std([r['average_precision'] for r in rows],ddof=1)),
                  elapsed_seconds=time.perf_counter()-start,cv_folds=folds,n_rows=len(X),n_raw_features=X.shape[1],
                  warning_count=len(warning_messages),warning_examples=' | '.join(sorted(set(warning_messages)))[:1000])
    return result


def threshold_choices(y,score):
    p,r,t=precision_recall_curve(y,score)
    f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12)
    best=int(np.argmax(f));valid=np.flatnonzero(r[:-1]>=.90)
    recall_idx=int(valid[np.argmax(p[:-1][valid])]) if len(valid) else best
    return {'best_f1':float(t[best]),'recall_90':float(t[recall_idx])}
