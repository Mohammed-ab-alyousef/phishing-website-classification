"""Execute bounded lab experiments on training data only; resume from CSV checkpoints."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import sys
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import functools
import itertools
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn import clone, set_config, config_context
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import DBSCAN
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier
from sklearn.feature_selection import (SelectKBest, SelectPercentile, SelectFromModel, RFE,
                                       VarianceThreshold, f_classif, chi2, mutual_info_classif)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, log_loss, brier_score_loss
from sklearn.metrics.pairwise import laplacian_kernel
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (StandardScaler, MinMaxScaler, PolynomialFeatures, OneHotEncoder, OrdinalEncoder)
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier, export_text
from imblearn import FunctionSampler
from imblearn.over_sampling import RandomOverSampler, SMOTE, SMOTENC
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from src.project import *

set_config(transform_output='pandas')
TABLES.mkdir(parents=True,exist_ok=True)
FIGURES.mkdir(parents=True,exist_ok=True)


def remove_missing(X,y):
    mask=~pd.DataFrame(X).isna().any(axis=1).to_numpy()
    if mask.sum()<30 or len(np.unique(np.asarray(y)[mask]))<2:raise ValueError('Too few complete cases')
    return X.iloc[mask],y.iloc[mask]


def remove_iqr(X,y):
    df=pd.DataFrame(X);cols=[c for c in ['length_url','domain_length','time_response'] if c in df]
    q1,q3=df[cols].quantile(.25),df[cols].quantile(.75)
    mask=~((df[cols]<q1-3*(q3-q1))|(df[cols]>q3+3*(q3-q1))).any(axis=1).to_numpy()
    return X.iloc[mask],y.iloc[mask]


def categorical_smote(X,y):
    names=list(X.columns)
    binary={'domain_in_ip','server_client_domain','tld_present_params','email_in_url','domain_spf',
            'tls_ssl_certificate','url_google_index','domain_google_index','url_shortened'}
    mask=np.array([c in binary or c.endswith('_absent') or c.startswith('missingindicator_') for c in names])
    sampler=SMOTENC(categorical_features=np.flatnonzero(mask).tolist(),random_state=42,k_neighbors=3)
    with config_context(transform_output='default'):
        return sampler.fit_resample(X,y)


def pearson_score(X,y):
    a=np.asarray(X);z=np.asarray(y)-np.mean(y)
    centered=a-a.mean(axis=0)
    return np.abs(centered.T@z/np.maximum(np.sqrt((centered**2).sum(0)*(z**2).sum()),1e-12))


def mi_score(X,y):
    # Known numeric flags/counts with a small number of values are explicitly discrete.
    discrete=np.array([len(np.unique(np.asarray(X)[:,j]))<=5 for j in range(np.asarray(X).shape[1])])
    return mutual_info_classif(X,y,discrete_features=discrete,random_state=42)


class ASNEncoder(TransformerMixin,BaseEstimator):
    def __init__(self,kind='onehot'):self.kind=kind
    def fit(self,X,y=None):
        self.encoder_=ColumnTransformer([('asn',OneHotEncoder(handle_unknown='ignore',sparse_output=False) if self.kind=='onehot' else OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1),['asn_ip'])],remainder='passthrough',verbose_feature_names_out=False)
        self.encoder_.fit(X);return self
    def transform(self,X):return self.encoder_.transform(X)


class ChiSelect(TransformerMixin,BaseEstimator):
    def __init__(self,k=20):self.k=k
    def fit(self,X,y):
        self.names_=np.array(getattr(X,'columns',[f'x{i}' for i in range(np.asarray(X).shape[1])]),dtype=object)
        self.scaler_=MinMaxScaler().fit(X)
        self.selector_=SelectKBest(chi2,k=self.k).fit(self.scaler_.transform(X),y)
        return self
    def transform(self,X):return self.selector_.transform(self.scaler_.transform(X))
    def get_feature_names_out(self,input_features=None):return self.names_[self.selector_.get_support()]


def checkpoint(row,filename):
    p=TABLES/filename
    data=pd.concat([pd.read_csv(p),pd.DataFrame([row])],ignore_index=True) if p.exists() else pd.DataFrame([row])
    data.to_csv(p,index=False)


def run_one(identifier,name,family,pipe,X,y,g,filename='shared_experiments.csv',folds=5):
    p=TABLES/filename
    if p.exists():
        old=pd.read_csv(p)
        if ((old.experiment_id==identifier)&(old.variant==name)&(old.family==family)&(old.status=='completed')).any():return
    start=time.perf_counter()
    try:
        row=cv_result(pipe,X,y,g,folds)
        row.update(status='completed',error='')
    except Exception as exc:
        row={'status':'failed','error':repr(exc),'n_rows':len(X),'cv_folds':folds,'elapsed_seconds':time.perf_counter()-start}
    row.update(experiment_id=identifier,variant=name,family=family,scope='training_only_bounded',seed=42)
    checkpoint(row,filename)
    print(f"{identifier} | {family} | {name}: {row['status']} AP={row.get('average_precision',float('nan')):.4f}",flush=True)


def run_shared(X,y,g):
    for family in FAMILIES:
        choices=[('C01','all_111_raw_candidates',dict(sentinel='retain',drop_asn=False)),
                 ('C03','semantic_sentinels',{}),('C03','all_minus_one_as_missing',dict(sentinel='missing')),
                 ('C04','mean_imputation',dict(impute='mean')),('C04','constant_imputation',dict(impute='constant')),
                 ('C04','knn_imputation',dict(impute='knn')),
                 ('C06','clip_training_quantiles',dict(numeric='clip')),
                 ('C07','equal_width_bins',dict(numeric='bins_width')),('C07','quantile_bins',dict(numeric='bins_quantile')),
                 ('C08','bin_mean_smoothing',dict(numeric='smooth_mean')),('C08','bin_median_smoothing',dict(numeric='smooth_median')),('C08','bin_boundary_smoothing',dict(numeric='smooth_boundary')),
                 ('C10','signed_log_inputs',dict(numeric='log')),('C10','yeo_johnson_inputs',dict(numeric='power')),
                 ('C11','safe_engineered_ratios',dict(engineer=True)),
                 ('C18','remove_constants',dict(selector=VarianceThreshold(1e-10))),
                 ('C19','correlation_filter_095',dict(selector=RedundancyFilter(.95))),
                 ('C21','pearson_top20',dict(selector=SelectKBest(pearson_score,k=20))),
                 ('C21','anova_top20',dict(selector=SelectKBest(f_classif,k=20))),
                 ('C22','chi2_top20',dict(selector=ChiSelect(20))),
                 ('C23','mutual_information_top20',dict(selector=SelectKBest(mi_score,k=20))),
                 ('C29','embedded_L1',dict(selector=SelectFromModel(LogisticRegression(solver='liblinear',l1_ratio=1,C=.1,max_iter=2000,random_state=42)))),
                 ('C29','embedded_tree',dict(selector=SelectFromModel(DecisionTreeClassifier(max_depth=5,random_state=42),threshold='mean'))),
                 ('C29','embedded_forest_selector_only',dict(selector=SelectFromModel(RandomForestClassifier(n_estimators=50,max_depth=5,random_state=42,n_jobs=2),threshold='median')))]
        for scaler in ['none','minmax','standard','robust']:choices.append(('C09',f'scale_{scaler}',dict(scale=scaler)))
        for pct in [10,20,30,50,70,100]:choices.append(('C24',f'anova_percentile_{pct}',dict(selector=SelectPercentile(f_classif,percentile=pct))))
        for k in [10,30,.95]:choices.append(('C30',f'pca_{k}',dict(scale='standard',selector=PCA(n_components=k,svd_solver='full'))))
        for k in [10,30]:choices.append(('C27',f'rfe_{k}',dict(selector=RFE(classifier(family),n_features_to_select=k,step=.25))))
        for weight in ['balanced',{0:1,1:1.5}]:
            m=classifier(family);m.set_params(class_weight=weight)
            choices.append(('C13',f'class_weight_{weight}',dict(model=m)))
        samplers={'random_under':RandomUnderSampler(random_state=42),'random_over':RandomOverSampler(random_state=42),
                  'plain_smote_teaching':SMOTE(random_state=42,k_neighbors=3),
                  'smotenc_flags':FunctionSampler(func=categorical_smote,validate=False),
                  'smote_then_under':ImbPipeline([('over',SMOTE(random_state=42,k_neighbors=3)),('under',RandomUnderSampler(random_state=42))])}
        for name,sampler in samplers.items():
            if name=='smote_then_under':continue
            choices.append(('C15' if name=='smotenc_flags' else 'C14',name,dict(sampler=sampler)))
        for identifier,name,kwargs in choices:
            run_one(identifier,name,family,make_pipeline(family,**kwargs),X,y,g)
        pipe=make_pipeline(family)
        pipe.steps.insert(1,('drop_missing_training',FunctionSampler(func=remove_missing,validate=False)))
        run_one('C05','drop_unavailable_lookup_training_only',family,pipe,X,y,g)
        pipe=make_pipeline(family)
        pipe.steps.insert(2,('iqr_training_only',FunctionSampler(func=remove_iqr,validate=False)))
        run_one('C06','iqr_remove_training_only',family,pipe,X,y,g)
        pipe=make_pipeline(family,drop_asn=False)
        pipe.steps.insert(3,('asn_encode',ASNEncoder('ordinal')))
        run_one('C12','asn_ordinal_with_unknown',family,pipe,X,y,g)
        # Cap high-cardinality encoding cost using the same documented training subset.
        pipe=make_pipeline(family,drop_asn=False)
        pipe.steps.insert(3,('asn_encode',ASNEncoder('onehot')))
        run_one('C12','asn_onehot',family,pipe,X,y,g)
        for n in [5,50]:
            rng=np.random.default_rng(100+n);aug=X.copy()
            for j in range(n):aug[f'noise_{j}']=rng.normal(size=len(X))
            for method,selector in [('all',None),('anova20',SelectKBest(f_classif,k=20))]:
                run_one('C31',f'{n}_noise_{method}',family,make_pipeline(family,selector=selector),aug,y,g)
        # Resampling stress test: deliberately skew training-only sample, fixed group folds.
        # Use explicit valid ratio 1.0; 0.3 from the medical lab is invalid on 52/48 data.
        take=np.flatnonzero(y.to_numpy()==0).tolist()+np.flatnonzero(y.to_numpy()==1)[:max(15,int((y==0).sum()/4))].tolist()
        aug=X.iloc[take].reset_index(drop=True);ay=y.iloc[take].reset_index(drop=True);ag=g[take]
        for name,sampler in [('imbalanced_no_handling',None),('combined_over_under',SMOTE(sampling_strategy=.8,random_state=42,k_neighbors=3))]:
            pipe=make_pipeline(family,sampler=sampler)
            if sampler is not None:pipe.steps.insert(-1,('under',RandomUnderSampler(sampling_strategy=1.,random_state=42)))
            run_one('C15',name,family,pipe,aug,ay,ag)
        # Source-feature ablation for availability and possible collection artifacts.
        blocks=json.loads((ROOT/'config/features.json').read_text())['groups']
        for name,cols in [('address_only',[c for c in X if c not in blocks['indicators_and_external']]),('external_only',blocks['indicators_and_external'])]:
            run_one('C11',name,family,make_pipeline(family),X[cols],y,g)


def selector_cv(family,cols,X,y,g):
    return cv_result(make_pipeline(family),X[cols],y,g,folds=3)['average_precision']


def run_wrappers(X,y,g):
    X,y,g=grouped_sample(X,y,g,max_rows=600,seed=82)
    candidate=WRAPPER_COLUMNS
    for family in FAMILIES:
        result_path=TABLES/f'wrapper_{FAMILIES.index(family)}.csv'
        if result_path.exists():continue
        rows=[]
        for direction in ['forward','backward']:
            selected=[] if direction=='forward' else list(candidate)
            while (len(selected)<4 if direction=='forward' else len(selected)>4):
                trials=[]
                for col in candidate:
                    if (direction=='forward' and col in selected) or (direction=='backward' and col not in selected):continue
                    subset=selected+[col] if direction=='forward' else [c for c in selected if c!=col]
                    trials.append((selector_cv(family,subset,X,y,g),col,subset))
                best=max(trials,key=lambda item:item[0]);selected=best[2]
                rows.append(dict(experiment_id='C25' if direction=='forward' else 'C26',family=family,direction=direction,step=len(selected),features='|'.join(selected),search_cv_ap=best[0],n_rows=len(X),scope='exploratory_selection_search_not_unbiased_final_score'))
            rows.append(dict(experiment_id='C25' if direction=='forward' else 'C26',family=family,direction=direction,step=4,features='|'.join(selected),search_cv_ap=selector_cv(family,selected,X,y,g),n_rows=len(X),scope='exploratory_selection_search_not_unbiased_final_score'))
        # RFECV equivalent: search number of RFE features with grouped CV and preprocessing within each fold.
        grid=GridSearchCV(make_pipeline(family,selector=RFE(classifier(family),step=1,n_features_to_select=4)),{'select__n_features_to_select':[2,4,6,8]},cv=list(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(X[candidate],y,g)),scoring='average_precision',n_jobs=1)
        grid.fit(X[candidate],y)
        for k,score in zip(grid.cv_results_['param_select__n_features_to_select'],grid.cv_results_['mean_test_score']):
            rows.append(dict(experiment_id='C28',family=family,direction='grouped_RFE_CV',step=int(k),features='number_tuned',search_cv_ap=score,n_rows=len(X),scope='exploratory_search_score; not_nested'))
        pd.DataFrame(rows).to_csv(result_path,index=False)
        print('Wrappers complete:',family,flush=True)


def run_diagnostics(X,y,g):
    # Group CV curves and scalar hyperparameter curves shared across families.
    for family in FAMILIES:
        for size in [400,800,1600]:
            a,b,c=grouped_sample(X,y,g,size,seed=91)
            run_one('C35',f'learning_size_{size}',family,make_pipeline(family),a,b,c,'curves.csv')
        parameter='max_depth' if family=='Decision Tree' else 'C'
        for value in ([2,5,10,16] if parameter=='max_depth' else [.01,.1,1,10]):
            model=classifier(family);model.set_params(**{parameter:value})
            run_one('C36',f'{parameter}_{value}',family,make_pipeline(family,model=model),X,y,g,'curves.csv')
        # Nested CV: inner and outer grouping preserved, independent preprocessing.
        for outer,(tr,va) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=73).split(X,y,g)):
            key=f'outer_{outer}'
            p=TABLES/'nested_cv.csv'
            if p.exists() and ((pd.read_csv(p).family==family)&(pd.read_csv(p).outer_fold==outer)).any():continue
            inner=list(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(X.iloc[tr],y.iloc[tr],g[tr]))
            grid=GridSearchCV(make_pipeline(family),{f'model__{parameter}':([3,8] if parameter=='max_depth' else [.1,1])},cv=inner,scoring='average_precision',n_jobs=1)
            grid.fit(X.iloc[tr],y.iloc[tr])
            checkpoint(dict(experiment_id='C37',family=family,outer_fold=outer,inner_best_ap=grid.best_score_,outer_ap=average_precision_score(y.iloc[va],scores(grid,X.iloc[va])),n_rows=len(X),inner_folds=3,outer_folds=3,best_params=str(grid.best_params_)),'nested_cv.csv')
        # Bootstrap instability and selection stability on distinct groups, never test data.
        p=TABLES/f'stability_{FAMILIES.index(family)}.csv'
        if not p.exists():
            held=list(StratifiedGroupKFold(5,shuffle=True,random_state=19).split(X,y,g))[0]
            tr,va=held;rng=np.random.default_rng(42);rows=[];feature_rows=[]
            unique=np.unique(g[tr]);group_to_ids={key:tr[g[tr]==key] for key in unique}
            for b in range(20):
                drawn=rng.choice(unique,size=len(unique),replace=True);idx=np.concatenate([group_to_ids[k] for k in drawn])
                model=make_pipeline(family,selector=RFE(classifier(family),n_features_to_select=10,step=.5)).fit(X.iloc[idx],y.iloc[idx])
                score=scores(model,X.iloc[va]);pred=model.predict(X.iloc[va])
                rows.append(dict(experiment_id='C39',family=family,bootstrap=b,average_precision=average_precision_score(y.iloc[va],score),f1=f1_score(y.iloc[va],pred),root=int(model.named_steps['model'].tree_.feature[0]) if family=='Decision Tree' else -1))
                names=model[:-2].get_feature_names_out()
                support=model.named_steps['select'].get_support()
                feature_rows.extend(dict(experiment_id='C32',family=family,bootstrap=b,feature=str(name)) for name in names[support])
            pd.DataFrame(rows).to_csv(p,index=False)
            pd.DataFrame(feature_rows).to_csv(TABLES/f'selection_stability_{FAMILIES.index(family)}.csv',index=False)


def main():
    X,y,g=load_partition('train')
    X,y,g=grouped_sample(X,y,g,max_rows=1600)
    dump_json(ROOT/'reports/exploration_sample.json',dict(n_rows=len(X),groups=len(set(g)),class_counts=y.value_counts().to_dict(),seed=42,cv_folds=5,source='train only',note='Wrappers use ~600 rows, internal 3-fold search; nested CV uses 3x3 folds. These exploratory scores do not replace full-training finalist tuning.'))
    phase=sys.argv[1] if len(sys.argv)>1 else 'shared'
    if phase=='shared':run_shared(X,y,g)
    elif phase=='wrappers':run_wrappers(X,y,g)
    elif phase=='diagnostics':run_diagnostics(X,y,g)
    else:raise ValueError(phase)


if __name__=='__main__':main()
