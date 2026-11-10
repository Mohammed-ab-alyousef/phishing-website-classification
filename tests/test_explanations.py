import unittest
import numpy as np
from src.inference import sample_data,input_columns,predict_frame
from src.explanations import explain_record

class ExplanationChecks(unittest.TestCase):
    def test_identical_reference_zero_effect(self):
        X=sample_data()[input_columns()].iloc[:1]
        for family in ['Logistic Regression','SVM','Decision Tree']:
            result=explain_record(X,family)
            np.testing.assert_allclose(result.score_effect,0,atol=1e-8)

    def test_effect_matches_real_replacement_and_ignored_asn(self):
        X=sample_data()[input_columns()].iloc[[2]].copy()
        X.asn_ip=999999
        for family in ['Logistic Regression','SVM','Decision Tree']:
            result=explain_record(X,family).set_index('feature')
            altered=X.copy();altered.length_url=sample_data().iloc[0].length_url
            expected=predict_frame(X,family).score.iloc[0]-predict_frame(altered,family).score.iloc[0]
            self.assertAlmostEqual(result.loc['length_url','score_effect'],expected,places=7)
            self.assertAlmostEqual(result.loc['asn_ip','score_effect'],0,places=7)

    def test_batch_rejected(self):
        with self.assertRaises(ValueError):explain_record(sample_data().head(2))
