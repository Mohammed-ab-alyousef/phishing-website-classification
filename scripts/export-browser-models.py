"""Export fixed sklearn inference to transparent numeric JSON for private browser inference.

No training, no new test predictions. Validate against Python on a validation sample.
"""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.project import ROOT,load_partition,dump_json
from src.inference import metadata,load_model,predict_frame,input_columns,sample_data


def main():
    directory=ROOT/'web';directory.mkdir(exist_ok=True)
    features=input_columns();raw_index={c:i for i,c in enumerate(features)}
    exported={'version':1,'source':'frozen sklearn pipelines; no retraining','features':features,'winner':metadata()['winner'],'models':[]}
    for item in metadata()['models']:
        family=item['summary']['family'];pipe,info=load_model(family)
        sem=pipe.named_steps['semantic'];imp=pipe.named_steps['impute'].imputer_
        assert sem.mode=='semantic' and sem.drop_asn and not sem.engineer
        assert pipe.named_steps['numeric'].kind=='identity'
        specs=[]
        for col in sem.get_feature_names_out():
            if col.endswith('_absent'):
                anchor=col.replace('_absent','_length');specs.append({'source':raw_index[anchor],'kind':'absence'})
            else:
                structural=col.endswith(('_directory','_file','_params')) or col in ['directory_length','file_length','params_length']
                specs.append({'source':raw_index[col],'kind':'structural' if structural else 'external'})
        scaler=pipe.named_steps['scale']
        data={'name':family,'threshold':info['threshold'],'score_type':info['score_type'],
              'preprocess':{'specs':specs,'statistics':imp.statistics_.tolist(),'indicator_indices':imp.indicator_.features_.tolist(),
                            'mean':None if isinstance(scaler,str) else scaler.mean_.tolist(),
                            'scale':None if isinstance(scaler,str) else scaler.scale_.tolist()},
              'python_model_sha256':info['model_sha256']}
        clf=pipe.named_steps['model']
        if family=='Logistic Regression':
            data.update(kind='logistic',coef=clf.coef_[0].tolist(),intercept=float(clf.intercept_[0]))
        elif family=='SVM':
            kernel=pipe.named_steps['kernel_map']
            assert kernel.kernel=='rbf' and kernel.gamma==.01
            # z = K(X,components) @ normalization.T; z @ coef = K @ alpha
            alpha=kernel.normalization_.T@clf.coef_[0]
            data.update(kind='nystroem_svm',components=np.asarray(kernel.components_).tolist(),gamma=float(kernel.gamma),alpha=alpha.tolist(),intercept=float(clf.intercept_[0]))
        else:
            t=clf.tree_
            data.update(kind='tree',feature=t.feature.tolist(),thresholds=t.threshold.tolist(),left=t.children_left.tolist(),right=t.children_right.tolist(),values=t.value[:,0,:].tolist())
        exported['models'].append(data)
    (directory/'models.json').write_text(json.dumps(exported,separators=(',',':'),allow_nan=False),encoding='utf8')
    samples=sample_data()
    schema=json.loads((ROOT/'config/features.json').read_text(encoding='utf8'))
    config={'samples':samples[features].to_dict(orient='records'),'sample_labels':samples.phishing.astype(int).tolist(),'groups':schema['groups'],
            'metrics':json.loads(pd.read_csv(ROOT/'reports/tables/final_test_comparison.csv').to_json(orient='records')),
            'confidence_intervals':pd.read_csv(ROOT/'reports/tables/confidence_intervals.csv').to_dict(orient='records'),
            'ranges':json.loads((ROOT/'config/input_contract.json').read_text(encoding='utf8'))['features']}
    (directory/'data.json').write_text(json.dumps(config,separators=(',',':'),allow_nan=False),encoding='utf8')
    # Validation-only parity fixtures, including perturbed records supplied as experiments.
    X,_,_=load_partition('validation');X=X.head(120).copy()
    altered=X.iloc[:20].copy();altered.length_url=altered.length_url+7;altered.qty_hyphen_url=altered.qty_hyphen_url+1
    X=pd.concat([X,altered],ignore_index=True)
    fixture={'rows':X[features].to_numpy().tolist(),'expected':{family:predict_frame(X,family)[['score','predicted_phishing']].to_dict(orient='records') for family in ['Logistic Regression','SVM','Decision Tree']}}
    (ROOT/'work/browser-parity-fixture.json').write_text(json.dumps(fixture,separators=(',',':')),encoding='utf8')
    print('Exported models for browser-only inference:',(directory/'models.json').stat().st_size,'bytes; validation fixtures:',len(X))


if __name__=='__main__':main()
