import json
import unittest
from pathlib import Path
from sklearn.base import is_classifier
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from src.project import load_partition,grouped_sample
from src.classification_expansion import SPECS,BOUNDED_SPECS,build_estimator

ROOT=Path(__file__).resolve().parents[1]

class ExpansionBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X,y,g=load_partition('train')
        cls.X,cls.y,cls.g=grouped_sample(X,y,g,400)

    def test_all_lab_classifier_classes_have_an_explicit_mapping(self):
        evidence=json.loads((ROOT/'reports/classification_expansion/lab_classifier_inventory.json').read_text(encoding='utf-8'))
        classes={r['class'] for f in evidence for r in f['classifier_calls']}
        mapped={'BaggingClassifier','CalibratedClassifierCV','DecisionTreeClassifier',
            'DummyClassifier','GaussianNB','GradientBoostingClassifier','KNeighborsClassifier',
            'LinearSVC','LogisticRegression','MLPClassifier','OneVsOneClassifier',
            'OneVsRestClassifier','Perceptron','RandomForestClassifier','SGDClassifier','SVC','sm.Logit'}
        self.assertEqual(classes,mapped)
        self.assertEqual(len(SPECS),14)
        self.assertEqual(len(BOUNDED_SPECS),12)
        for spec in SPECS+BOUNDED_SPECS:
            self.assertTrue(is_classifier(build_estimator(spec,self.X,self.y,self.g)),spec[0])

    def test_calibration_fits_entire_pipeline_inside_grouped_inner_folds(self):
        for key in ['cal_svc','cal_linear']:
            spec=next(s for s in BOUNDED_SPECS if s[0]==key)
            m=build_estimator(spec,self.X,self.y,self.g)
            self.assertIsInstance(m,CalibratedClassifierCV)
            self.assertIsInstance(m.estimator,Pipeline)
            self.assertEqual(m.estimator.steps[0][0],'semantic')
            for tr,va in m.cv:
                self.assertFalse(set(self.g[tr])&set(self.g[va]))

    def test_one_vs_one_supports_dataframe_preparation_and_prediction(self):
        spec=next(s for s in BOUNDED_SPECS if s[0]=='ovo')
        m=build_estimator(spec,self.X,self.y,self.g).fit(self.X,self.y)
        self.assertEqual(m.predict(self.X.iloc[:3]).shape,(3,))

if __name__=='__main__':unittest.main()
