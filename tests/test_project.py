"""Meaningful regression checks for leakage boundaries, transforms and saved artifacts."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn import set_config
from src.project import *

set_config(transform_output='pandas')


class ProjectChecks(unittest.TestCase):
    def test_test_partition_locked_by_default(self):
        with self.assertRaisesRegex(ValueError,'locked'):
            load_partition('test')

    def test_all_partitions_group_disjoint_without_opening_test_features(self):
        rows=pd.read_csv(ROOT/'data/splits/row-mapping.csv')
        self.assertTrue(rows.source_row_id.is_unique)
        self.assertEqual(len(rows),58645)
        self.assertEqual(rows.groupby('group_id')['split'].nunique().max(),1)
        for _,part in rows.groupby('split'):
            share=part.phishing.mean()
            self.assertTrue(.4<=share<=.6)

    def test_semantics_preserve_absence_and_missing_distinction(self):
        frame=pd.DataFrame({'directory_length':[-1,4],'qty_dot_directory':[-1,1],
                            'time_response':[-1,2.0],'length_url':[10,20],'asn_ip':[123,321]})
        transformed=SentinelFeatures().fit_transform(frame)
        self.assertEqual(transformed.directory_absent.tolist(),[1,0])
        self.assertEqual(transformed.directory_length.tolist(),[0,4])
        self.assertTrue(np.isnan(transformed.time_response.iloc[0]))
        self.assertNotIn('asn_ip',transformed)

    def test_imputer_does_not_learn_from_prediction_data(self):
        train=pd.DataFrame({'value':[1.,3.,np.nan]})
        future=pd.DataFrame({'value':[np.nan,999999.]})
        imputer=FrameImputer().fit(train)
        first=imputer.transform(future).iloc[0,0]
        self.assertEqual(first,2.)
        self.assertEqual(imputer.transform(future.iloc[:1]).iloc[0,0],2.)

    def test_grouped_sample_keeps_complete_groups(self):
        X=pd.DataFrame({'x':range(10)});y=pd.Series([0,0,1,1,0,0,1,1,0,0]);g=np.repeat(np.arange(5),2)
        a,b,c=grouped_sample(X,y,g,5)
        for group in set(c):self.assertEqual(sum(c==group),sum(g==group))

    def test_pipeline_roundtrip_predictions(self):
        X=pd.DataFrame({'length_url':[10,11,12,100,101,102],'time_response':[1,-1,2,8,9,10]});y=pd.Series([0,0,0,1,1,1])
        pipeline=make_pipeline('Logistic Regression').fit(X,y)
        cache=ROOT/'work';cache.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            path=Path(directory)/'model.joblib';joblib.dump(pipeline,path)
            np.testing.assert_allclose(scores(pipeline,X),scores(joblib.load(path),X))

    def test_feature_schema_excludes_target_and_metadata(self):
        config=json.loads((ROOT/'config/features.json').read_text())
        self.assertEqual(len(config['predictors']),111)
        self.assertEqual(len(set(config['predictors'])),111)
        self.assertFalse(set(['phishing','source_row_id','group_id'])&set(config['predictors']))

    def test_cv_is_group_aware(self):
        X,y,g=load_partition('train');X,y,g=grouped_sample(X,y,g,300)
        for train,val in StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X,y,g):
            self.assertFalse(set(g[train])&set(g[val]))

    def test_no_failed_latest_shared_experiments(self):
        p=TABLES/'shared_experiments.csv'
        if not p.exists():self.skipTest('Experiments not run')
        results=pd.read_csv(p).drop_duplicates(['experiment_id','variant','family'],keep='last')
        self.assertEqual(set(results.status),{'completed'})
        self.assertTrue(np.isfinite(results.average_precision).all())
        self.assertTrue(results.groupby('family').size().min()>=40)


if __name__=='__main__':unittest.main(verbosity=2)
