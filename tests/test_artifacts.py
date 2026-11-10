"""Validate completed research artifacts without reopening the held-out feature file."""
import hashlib
import json
import unittest
import nbformat
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score,average_precision_score
from src.project import ROOT,TABLES


class ArtifactChecks(unittest.TestCase):
    def test_freeze_and_model_checksums_unchanged_since_test(self):
        path=ROOT/'reports/frozen_finalists.json'
        evaluation=json.loads((ROOT/'reports/final_evaluation.json').read_text(encoding='utf8'))
        frozen=json.loads(path.read_text(encoding='utf8'))
        self.assertEqual(evaluation['frozen_document_sha256'],hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(evaluation['winner'],frozen['winner'])
        for model in frozen['models']:
            self.assertEqual(hashlib.sha256((ROOT/model['model_file']).read_bytes()).hexdigest(),model['model_sha256'])

    def test_report_metrics_match_saved_predictions(self):
        results=pd.read_csv(TABLES/'final_test_comparison.csv')
        for _,row in results.iterrows():
            predictions=pd.read_csv(TABLES/f"{row.family.lower().replace(' ','_')}_test_predictions.csv")
            self.assertEqual(len(predictions),11728)
            self.assertAlmostEqual(row.accuracy,accuracy_score(predictions.actual,predictions.predicted),places=12)
            self.assertAlmostEqual(row.f1,f1_score(predictions.actual,predictions.predicted),places=12)
            self.assertAlmostEqual(row.average_precision,average_precision_score(predictions.actual,predictions.score),places=12)

    def test_official_cv_folds_keep_predictor_groups_together(self):
        folds=pd.read_csv(TABLES/'final_training_cv_folds.csv')
        self.assertEqual(len(folds),35187)
        self.assertTrue(folds.training_row.is_unique)
        self.assertEqual(set(folds.fold),set(range(5)))
        self.assertEqual(folds.groupby('group_id').fold.nunique().max(),1)

    def test_all_notebooks_executed_without_errors(self):
        files=list((ROOT/'notebooks').glob('*.ipynb'))
        self.assertGreaterEqual(len(files),12)
        for path in files:
            book=nbformat.read(path,as_version=4);nbformat.validate(book)
            for cell in book.cells:
                if cell.cell_type=='code':
                    self.assertIsNotNone(cell.execution_count,str(path))
                    self.assertFalse(any(o.output_type=='error' for o in cell.outputs),str(path))

    def test_final_artifacts_present_and_not_placeholder(self):
        coverage=pd.read_csv(TABLES/'experiment_coverage.csv')
        self.assertEqual(coverage.experiment_id.nunique(),83)
        self.assertGreater((ROOT/'reports/project_report.html').stat().st_size,100000)
        self.assertGreater(len(list((ROOT/'reports/figures').glob('*.png'))),15)
        summary=pd.read_csv(TABLES/'development_comparison.csv')
        self.assertTrue(summary.candidates.eq(8).all())
        self.assertTrue(summary.folds.eq(5).all())
        self.assertTrue(summary.training_rows.eq(35187).all())


if __name__=='__main__':unittest.main(verbosity=2)
