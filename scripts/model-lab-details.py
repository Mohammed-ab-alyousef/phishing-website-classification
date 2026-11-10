"""Model-specific lab extensions on a bounded training-only holdout."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import itertools
import json
import time
import warnings
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy.special import expit
from scipy.stats import loguniform
from sklearn import clone,set_config
from sklearn.calibration import CalibratedClassifierCV,CalibrationDisplay
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs,make_moons,make_classification
from sklearn.ensemble import RandomForestClassifier,BaggingClassifier
from sklearn.feature_selection import SelectKBest,f_classif
from sklearn.inspection import DecisionBoundaryDisplay,permutation_importance
from sklearn.kernel_approximation import Nystroem,RBFSampler
from sklearn.linear_model import LogisticRegression,SGDClassifier
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score,log_loss,brier_score_loss
from sklearn.metrics.pairwise import laplacian_kernel
from sklearn.model_selection import StratifiedGroupKFold,GridSearchCV,RandomizedSearchCV
from sklearn.pipeline import Pipeline as SkPipeline,make_pipeline as skpipe
from sklearn.preprocessing import PolynomialFeatures,StandardScaler,OrdinalEncoder,OneHotEncoder
from sklearn.svm import SVC,LinearSVC
from sklearn.tree import DecisionTreeClassifier,export_text,plot_tree
from src.project import *

set_config(transform_output='pandas')
warnings.filterwarnings('ignore',category=FutureWarning)


def save(rows,name):pd.DataFrame(rows).to_csv(TABLES/name,index=False)


def evaluate(model,A,ay,B,by,label,family,identifier):
    t=time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');model.fit(A,ay)
    elapsed=time.perf_counter()-t
    start=time.perf_counter();score=scores(model,B);prediction_seconds=time.perf_counter()-start
    result=dict(experiment_id=identifier,family=family,variant=label,**metrics(by,model.predict(B),score,hasattr(model,'predict_proba')),
                train_average_precision=average_precision_score(ay,scores(model,A)),fit_seconds=elapsed,predict_seconds=prediction_seconds,
                train_rows=len(A),holdout_rows=len(B),scope='bounded_training_group_holdout',warning_count=len(caught),warnings=' | '.join(dict.fromkeys(str(w.message) for w in caught))[:1000])
    return result,model


def main():
    X,y,g=load_partition('train');X,y,g=grouped_sample(X,y,g,1600)
    tr,va=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X,y,g))[0]
    A,B=X.iloc[tr],X.iloc[va];ay,by=y.iloc[tr],y.iloc[va]
    assert not set(g[tr])&set(g[va])
    prep=make_pipeline('Logistic Regression')[:-1].fit(A,ay)
    ZA,ZB=prep.transform(A),prep.transform(B)
    names=prep.get_feature_names_out()
    # Common fold-fitted diagnostic statistics.
    a=FrameImputer().fit_transform(SentinelFeatures().fit_transform(A))
    corr=a.corr();corr.to_csv(TABLES/'training_correlations.csv')
    F,p=f_classif(ZA,ay);rank=np.argsort(np.nan_to_num(F,nan=-1))[::-1]
    save([dict(feature=names[i],F=F[i],p=p[i]) for i in rank],'anova_ranking.csv')
    zsmall=np.asarray(ZA)[:,rank[:10]]
    zsmall=sm.add_constant(zsmall)
    save([dict(feature=names[rank[i]],vif=variance_inflation_factor(zsmall,i+1)) for i in range(10)],'vif.csv')
    pca=__import__('sklearn.decomposition',fromlist=['PCA']).PCA().fit(ZA)
    save([dict(component=i+1,explained_ratio=v,cumulative=np.cumsum(pca.explained_variance_ratio_)[i]) for i,v in enumerate(pca.explained_variance_ratio_)],'pca_variance.csv')
    db=DBSCAN(eps=2,min_samples=10).fit(np.asarray(ZA)[:,rank[:5]])
    save([dict(cluster=int(k),count=int(v)) for k,v in pd.Series(db.labels_).value_counts().items()],'dbscan_review.csv')
    save([dict(feature=c,minimum=float(a[c].min()),maximum=float(a[c].max()),minus_one_original=int(A[c].eq(-1).sum()) if c in A else 0) for c in a],'quality_training.csv')

    lrrows=[]
    for name,model in [('L2',LogisticRegression(C=1,solver='liblinear',l1_ratio=0,max_iter=2000)),('L1',LogisticRegression(C=.1,solver='liblinear',l1_ratio=1,max_iter=2000)),('ElasticNet',LogisticRegression(C=.1,solver='saga',l1_ratio=.5,max_iter=1000,tol=.002,random_state=42))]:
        result,fit=evaluate(make_pipeline('Logistic Regression',model=model),A,ay,B,by,name,'Logistic Regression','L03');lrrows.append(result)
        if name=='L2':base=fit
    probe=B.head(8);dec=base.decision_function(probe);prob=base.predict_proba(probe)[:,1]
    np.testing.assert_allclose(expit(dec),prob)
    save([dict(log_odds=z,sigmoid=float(expit(z)),probability=p) for z,p in zip(dec,prob)],'sigmoid_check.csv')
    coefs=base.named_steps['model'].coef_[0]
    save([dict(feature=n,coefficient=v,odds_ratio=np.exp(np.clip(v,-30,30))) for n,v in zip(names,coefs)],'logistic_coefficients.csv')
    for solver in ['liblinear','lbfgs','newton-cg','sag','saga']:
        for scale in ['none','standard']:
            result,fit=evaluate(make_pipeline('Logistic Regression',scale=scale,model=LogisticRegression(solver=solver,C=.1,max_iter=300,tol=.002,random_state=42)),A,ay,B,by,f'{solver}_{scale}','Logistic Regression','L04')
            result['iterations']=int(np.max(fit.named_steps['model'].n_iter_));lrrows.append(result)
    for k in [1,4,8]:
        result,_=evaluate(make_pipeline('Logistic Regression',selector=SelectKBest(f_classif,k=k)),A,ay,B,by,f'{k}_features','Logistic Regression','L02');lrrows.append(result)
    for degree in [1,2,3]:
        pipe=make_pipeline('Logistic Regression');pipe.steps.insert(-1,('expand',PolynomialFeatures(degree,include_bias=False)));pipe.steps.insert(-1,('rescale',StandardScaler()))
        result,_=evaluate(pipe,A[WRAPPER_COLUMNS],ay,B[WRAPPER_COLUMNS],by,f'polynomial_{degree}','Logistic Regression','L09');lrrows.append(result)
    # noise/near-duplicate behavior with weaker vs stronger regularization.
    rng=np.random.default_rng(42)
    for kind in ['noise','duplicates']:
        a,b=A.copy(),B.copy()
        for j in range(10):
            a[f'added_{j}']=rng.normal(size=len(a)) if kind=='noise' else a.length_url+rng.normal(0,.01,len(a))
            b[f'added_{j}']=rng.normal(size=len(b)) if kind=='noise' else b.length_url+rng.normal(0,.01,len(b))
        result,_=evaluate(make_pipeline('Logistic Regression'),a,ay,b,by,kind,'Logistic Regression','L10');lrrows.append(result)
    save(lrrows,'logistic_extensions.csv')
    # Bounded inference on predeclared continuous variables; avoid claiming causal effects.
    cols=['length_url','domain_length','time_response','time_domain_activation','qty_redirects']
    inf=make_pipeline('Logistic Regression')[:-1].fit(A[cols]);ia=inf.transform(A[cols]);ia=ia.loc[:,ia.nunique()>1]
    ia=ia.iloc[:,:5]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');fit=sm.Logit(ay,sm.add_constant(ia)).fit(disp=False,maxiter=200)
    ci=fit.conf_int();save([dict(feature=n,coefficient=fit.params[n],p_value=fit.pvalues[n],ci_low=ci.loc[n,0],ci_high=ci.loc[n,1],odds_ratio=np.exp(fit.params[n])) for n in fit.params.index],'logistic_inference.csv')
    # Group-bootstrap coefficients, train only.
    bootstrap=[];unique=np.unique(g[tr]);rng=np.random.default_rng(75)
    for b in range(20):
        keys=rng.choice(unique,len(unique),replace=True);idx=np.concatenate([tr[g[tr]==key] for key in keys])
        m=make_pipeline('Logistic Regression').fit(X.iloc[idx],y.iloc[idx])
        bootstrap.extend(dict(bootstrap=b,feature=n,coefficient=float(v)) for n,v in zip(m[:-1].get_feature_names_out(),m.named_steps['model'].coef_[0]))
    save(bootstrap,'logistic_bootstrap_coefficients.csv')
    # SGD curves isolate feature scaling and use the held-out training portion.
    gd=[]
    for family,loss in [('Logistic Regression','log_loss'),('SVM','hinge')]:
        for scaled in [False,True]:
            p=make_pipeline(family,scale='standard' if scaled else 'none')[:-1].fit(A,ay)
            a,b=p.transform(A),p.transform(B);model=SGDClassifier(loss=loss,learning_rate='invscaling',eta0=.01,random_state=42)
            for epoch in range(1,21):
                model.partial_fit(a,ay,classes=np.array([0,1]))
                row=dict(family=family,scaled=scaled,epoch=epoch,average_precision=average_precision_score(by,model.decision_function(b)))
                if loss=='log_loss':row['log_loss']=log_loss(by,model.predict_proba(b))
                gd.append(row)
    save(gd,'sgd_curves.csv')
    print('Logistic extensions complete',flush=True)

    svmrows=[]
    variants={'LinearSVC':LinearSVC(C=.1,max_iter=10000,random_state=42),'SVC_linear':SVC(kernel='linear',C=.1,max_iter=20000),
              'RBF':SVC(C=1,kernel='rbf'),'poly_degree2':SVC(kernel='poly',degree=2,coef0=1,C=1),
              'poly_degree3':SVC(kernel='poly',degree=3,coef0=1,C=1),'sigmoid':SVC(kernel='sigmoid',C=1,gamma=.001,coef0=0),
              'SGD_hinge':SGDClassifier(loss='hinge',random_state=42)}
    for name,m in variants.items():
        result,fit=evaluate(make_pipeline('SVM',model=m),A,ay,B,by,name,'SVM','S01' if name in ['LinearSVC','SVC_linear','SGD_hinge'] else 'S02')
        if hasattr(fit.named_steps['model'],'n_support_'):result['support_vectors']=int(fit.named_steps['model'].n_support_.sum())
        svmrows.append(result)
    for C in [.1,1,10]:
        for gamma in [.001,.01,.1]:
            result,_=evaluate(make_pipeline('SVM',model=SVC(C=C,gamma=gamma)),A,ay,B,by,f'C={C};gamma={gamma}','SVM','S03');svmrows.append(result)
    for coef0 in [0,1]:
        result,_=evaluate(make_pipeline('SVM',model=SVC(kernel='poly',degree=2,coef0=coef0)),A,ay,B,by,f'poly_coef0={coef0}','SVM','S04');svmrows.append(result)
    # Approximation transformers after fold-fitted scaling.
    for name,transform in [('Nystroem',Nystroem(gamma=.01,n_components=80,random_state=42)),('RBFSampler',RBFSampler(gamma=.01,n_components=80,random_state=42)),('explicit_poly',PolynomialFeatures(2,include_bias=False))]:
        pipe=make_pipeline('SVM');pipe.steps.insert(-1,('kernel_map',transform))
        a,b=(A[WRAPPER_COLUMNS],B[WRAPPER_COLUMNS]) if name=='explicit_poly' else (A,B)
        result,_=evaluate(pipe,a,ay,b,by,name,'SVM','S08' if name=='explicit_poly' else 'S09');svmrows.append(result)
    result,_=evaluate(make_pipeline('SVM',model=SVC(kernel=laplacian_kernel,C=1)),A,ay,B,by,'custom_laplacian','SVM','S10');svmrows.append(result)
    # Calibration CV splits the RAW inputs; complete pipeline fitted inside folds.
    calrows=[];calfolds=list(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(A,ay,g[tr]))
    for family in FAMILIES:
        if family!='SVM':
            result,_=evaluate(make_pipeline(family),A,ay,B,by,'uncalibrated',family,'C38');calrows.append(result)
        for method in ['sigmoid','isotonic']:
            cal=CalibratedClassifierCV(make_pipeline(family),cv=calfolds,method=method,n_jobs=1)
            result,_=evaluate(cal,A,ay,B,by,method,family,'C38');calrows.append(result)
    for name,m in [('SVC_probability',SVC(probability=True,random_state=42)),('SVC_no_probability',SVC())]:
        result,_=evaluate(make_pipeline('SVM',model=m),A,ay,B,by,name,'SVM','S11');svmrows.append(result)
    save(calrows,'calibration_comparison.csv')
    # Randomized search is bounded; grouped CV still evaluates the whole pipeline.
    rand=RandomizedSearchCV(make_pipeline('SVM',model=SVC()),{'model__C':loguniform(.1,10),'model__gamma':loguniform(.001,.1)},n_iter=6,cv=calfolds,scoring='average_precision',random_state=42,n_jobs=1).fit(A,ay)
    pd.DataFrame(rand.cv_results_).to_csv(TABLES/'svm_randomized_search.csv',index=False)
    for k in [5,10,20,40,80]:
        result,_=evaluate(make_pipeline('SVM',selector=SelectKBest(f_classif,k=k)),A,ay,B,by,f'anova_{k}','SVM','S13');svmrows.append(result)
    m1=make_pipeline('SVM',model=SVC()).fit(A,ay);m2=clone(m1).fit(A,ay)
    dump_json(ROOT/'reports/svm_determinism.json',dict(same_support=bool(np.array_equal(m1.named_steps['model'].support_,m2.named_steps['model'].support_)),same_decisions=bool(np.allclose(m1.decision_function(B),m2.decision_function(B)))))
    save(svmrows,'svm_extensions.csv')
    print('SVM extensions complete',flush=True)

    treerows=[];stumps=[]
    # Stump analysis uses training only, with imputation before splitting.
    raw=make_pipeline('Decision Tree')[:-1].fit(A,ay);ta,tb=raw.transform(A),raw.transform(B)
    for col in ta:
        m=DecisionTreeClassifier(max_depth=1,random_state=42).fit(ta[[col]],ay);t=m.tree_
        if t.node_count>1:
            left,right=t.children_left[0],t.children_right[0]
            weighted=(t.n_node_samples[left]*t.impurity[left]+t.n_node_samples[right]*t.impurity[right])/t.n_node_samples[0]
            stumps.append(dict(feature=col,threshold=t.threshold[0],weighted_gini=weighted,gini_decrease=t.impurity[0]-weighted))
    save(stumps,'tree_stumps.csv')
    variants={f'depth_{d}':DecisionTreeClassifier(max_depth=d,min_samples_leaf=1,random_state=42) for d in [1,2,3,5,8,None]}
    variants.update({'gini_matched':DecisionTreeClassifier(criterion='gini',max_depth=8,min_samples_leaf=10,random_state=42),
                     'entropy':DecisionTreeClassifier(criterion='entropy',max_depth=8,min_samples_leaf=10,random_state=42),
                     'leaf_nodes_12':DecisionTreeClassifier(max_leaf_nodes=12,random_state=42),
                     'min_impurity_001':DecisionTreeClassifier(min_impurity_decrease=.001,random_state=42),
                     'random_features':DecisionTreeClassifier(max_features='sqrt',max_depth=8,random_state=42)})
    for name,m in variants.items():
        result,fit=evaluate(make_pipeline('Decision Tree',model=m),A,ay,B,by,name,'Decision Tree','T03' if name.startswith('depth') else 'T05')
        t=fit.named_steps['model'];result.update(depth=t.get_depth(),leaves=t.get_n_leaves());treerows.append(result)
    path=DecisionTreeClassifier(random_state=42).cost_complexity_pruning_path(ta,ay)
    # Candidate values are computed from this TRAIN portion only; holdout remains untouched.
    alphas=np.unique(np.quantile(path.ccp_alphas,[0,.25,.5,.75,.9]))
    for alpha in alphas:
        result,fit=evaluate(make_pipeline('Decision Tree',model=DecisionTreeClassifier(ccp_alpha=float(alpha),random_state=42)),A,ay,B,by,f'ccp_alpha={alpha}','Decision Tree','T06')
        result.update(depth=fit.named_steps['model'].get_depth(),leaves=fit.named_steps['model'].get_n_leaves(),alpha=alpha);treerows.append(result)
    t=DecisionTreeClassifier(max_depth=3,min_samples_leaf=10,random_state=42).fit(ta,ay)
    (ROOT/'reports/tree_rules.txt').write_text(export_text(t,feature_names=list(ta.columns)),encoding='utf8')
    plt.figure(figsize=(20,8));plot_tree(t,feature_names=ta.columns,class_names=['Legitimate','Phishing'],filled=True,rounded=True,fontsize=8);plt.tight_layout();plt.savefig(FIGURES/'interpretable_tree.png',dpi=130);plt.close()
    paths=[]
    for i in range(5):
        for node in t.decision_path(tb.iloc[[i]]).indices:
            leaf=t.tree_.children_left[node]==-1
            paths.append(dict(record=i,node=int(node),leaf=leaf,feature='' if leaf else ta.columns[t.tree_.feature[node]],threshold=float(t.tree_.threshold[node]),prediction=int(t.predict(tb.iloc[[i]])[0])))
    save(paths,'tree_decision_paths.csv')
    # Numerical rescaling check.
    variantscaled=DecisionTreeClassifier(max_depth=5,random_state=42).fit(ta*1000-7,ay)
    unscaled=DecisionTreeClassifier(max_depth=5,random_state=42).fit(ta,ay)
    dump_json(ROOT/'reports/tree_scaling_check.json',dict(agreement=float(np.mean(variantscaled.predict(tb*1000-7)==unscaled.predict(tb)))))
    # Native-NaN comparison is a labeled artificial-missingness diagnostic only.
    rng=np.random.default_rng(42);ma=ta.mask(rng.random(ta.shape)<.15);mb=tb.mask(rng.random(tb.shape)<.15)
    result,_=evaluate(DecisionTreeClassifier(max_depth=5,random_state=42),ma,ay,mb,by,'native_nan_15pct','Decision Tree','T12');treerows.append(result)
    from sklearn.impute import SimpleImputer
    result,_=evaluate(skpipe(SimpleImputer(),DecisionTreeClassifier(max_depth=5,random_state=42)),ma,ay,mb,by,'imputed_nan_15pct','Decision Tree','T12');treerows.append(result)
    for name,m in [('Random Forest',RandomForestClassifier(n_estimators=60,max_depth=8,random_state=42,n_jobs=1)),('Bagging',BaggingClassifier(n_estimators=30,random_state=42,n_jobs=1))]:
        result,_=evaluate(make_pipeline('Decision Tree',model=m),A,ay,B,by,name,'Auxiliary ensemble, not official finalist','T16');treerows.append(result)
    save(treerows,'tree_extensions.csv')
    print('Tree extensions complete',flush=True)

    # Permutation importance and fit/predict timing for every family on a shared holdout.
    importance=[];times=[]
    for family in FAMILIES:
        model=make_pipeline(family).fit(A,ay)
        perm=permutation_importance(model,B,by,n_repeats=3,scoring='average_precision',random_state=42,n_jobs=1)
        importance.extend(dict(family=family,feature=c,importance=float(v),std=float(s)) for c,v,s in zip(B.columns,perm.importances_mean,perm.importances_std))
        for n in [300,600,len(A)]:
            a,b,c=grouped_sample(A.reset_index(drop=True),ay.reset_index(drop=True),g[tr],n,seed=33)
            result,_=evaluate(make_pipeline(family),a,b,B,by,f'size_{len(a)}',family,'C40');times.append(result)
    save(importance,'permutation_importance.csv');save(times,'runtime_sizes.csv')
    dump_json(ROOT/'reports/model_extensions_status.json',dict(status='completed',source='bounded training-only group holdout',train_rows=len(A),holdout_rows=len(B),test_seen=False))


if __name__=='__main__':main()
