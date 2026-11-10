import json
import unittest
from io import StringIO
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from src.project import ROOT
from src.inference import input_columns,sample_data,validate_frame,predict_frame,compare_models


class InferenceChecks(unittest.TestCase):
    def test_missing_columns_explained(self):
        with self.assertRaisesRegex(ValueError,'أعمدة'):
            validate_frame(pd.DataFrame({'length_url':[12]}))

    def test_text_empty_nan_inf_rejected(self):
        frame=sample_data()[input_columns()].head(1).astype(object)
        for value in ['example.com',None,np.inf]:
            altered=frame.copy();altered.iloc[0,0]=value
            with self.assertRaises(ValueError):validate_frame(altered)
        with self.assertRaises(ValueError):validate_frame(frame.iloc[:0])

    def test_order_and_extra_target_do_not_change_prediction(self):
        frame=sample_data().head(2)
        expected=predict_frame(frame)
        reordered=frame[frame.columns[::-1]].copy();reordered.phishing=1-reordered.phishing
        np.testing.assert_allclose(expected.score,predict_frame(reordered).score)

    def test_csv_json_manual_single_and_batch_agree(self):
        frame=sample_data()[input_columns()].head(2)
        csv=pd.read_csv(StringIO(frame.to_csv(index=False)))
        obj=pd.DataFrame(json.loads(frame.to_json(orient='records')))
        a=predict_frame(frame);b=predict_frame(csv);c=predict_frame(obj)
        np.testing.assert_allclose(a.score,b.score,rtol=1e-7)
        np.testing.assert_allclose(a.score,c.score,rtol=1e-7)
        self.assertEqual(len(compare_models(frame)),6)
        np.testing.assert_allclose(predict_frame(frame.iloc[:1]).score,a.score.iloc[:1])


class StreamlitChecks(unittest.TestCase):
    def test_sample_predict_and_model_switch(self):
        app=AppTest.from_file(str(ROOT/'app/streamlit_app.py'),default_timeout=30).run()
        self.assertEqual(len(app.exception),0)
        app.button(key='predict').click().run()
        self.assertEqual(len(app.exception),0)
        self.assertGreater(len(app.dataframe),0)
        app.selectbox(key='family').set_value('Logistic Regression').run()
        app.button(key='predict').click().run()
        self.assertEqual(len(app.exception),0)
        self.assertTrue(any('احتمال' in m.label for m in app.metric))

    def test_json_input_and_validation_error(self):
        app=AppTest.from_file(str(ROOT/'app/streamlit_app.py'),default_timeout=30).run()
        app.radio(key='source').set_value('لصق JSON').run()
        app.text_area(key='json_data').set_value('{"length_url":10}').run()
        app.button(key='predict').click().run()
        self.assertEqual(len(app.exception),0)
        self.assertTrue(any('أعمدة' in error.value for error in app.error))


if __name__=='__main__':unittest.main(verbosity=2)
